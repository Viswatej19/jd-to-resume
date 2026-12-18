"""Stage C: Line-budgeted fact Selector / Planner with JD-relevance ordering and compression."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from openai import OpenAI

from src.fact_bank import FactBankStore, FactEntry
from src.llm_client import call_structured_openai
from src.schemas import (
    CoverageMap,
    JDProfile,
    LLMStageLog,
    PlannedBullet,
    PlannedProject,
    PlannedRole,
    PlannedSkillGroup,
    PlannedSubproject,
    ResumePlan,
)

# Line budget target for 2 pages at >= 10pt Calibri with >= 0.5in margins (Letter ~52 lines/page)
DEFAULT_LINE_BUDGET = 102
MAX_CHARS_PER_LINE_10PT = 92


def estimate_text_lines(text: str, chars_per_line: int = MAX_CHARS_PER_LINE_10PT) -> int:
    """Conservative line count estimate for a 10pt Calibri bullet/paragraph."""
    return max(1, math.ceil(len(text.strip()) / chars_per_line))


def estimate_plan_lines(plan: ResumePlan, store: FactBankStore) -> int:
    """Estimate total rendered lines across all sections of a ResumePlan."""
    lines = 5  # Header (name + headline + contact + spacer)
    if "summary" in plan.section_order:
        lines += 6  # Heading + 4 summary lines + spacing
    if "skills" in plan.section_order:
        lines += 2 + sum(
            estimate_text_lines(f"{g.category_label}: {', '.join(g.skills)}", 94)
            for g in plan.skill_groups
        )
    if "achievements" in plan.section_order and plan.achievement_facts:
        lines += 2
        for pb in plan.achievement_facts:
            fact = store.facts_by_id.get(pb.fact_id)
            if fact:
                txt = getattr(fact.variants, pb.variant)
                lines += estimate_text_lines(txt)
    if "experience" in plan.section_order:
        lines += 2  # PROFESSIONAL EXPERIENCE header
        for role in plan.roles:
            lines += 3  # Role title/dates + company
            for sp in role.subprojects:
                if sp.bullets:
                    lines += 2  # Subproject heading + spacing
                    for pb in sp.bullets:
                        fact = store.facts_by_id.get(pb.fact_id)
                        if fact:
                            lines += estimate_text_lines(getattr(fact.variants, pb.variant))
    if "projects" in plan.section_order and plan.projects_mode != "omitted":
        lines += 2
        if plan.projects_mode == "compact":
            lines += 2
        else:
            for proj in plan.projects:
                if proj.bullets:
                    lines += 2
                    for pb in proj.bullets:
                        fact = store.facts_by_id.get(pb.fact_id)
                        if fact:
                            lines += estimate_text_lines(getattr(fact.variants, pb.variant))
    if "education" in plan.section_order:
        lines += 3
    if "certifications" in plan.section_order:
        lines += 2 + len(store.static_profile.get("certifications", []))
    return lines


def score_facts_for_jd(
    jd: JDProfile, coverage: CoverageMap, store: FactBankStore
) -> Dict[str, float]:
    """Score every fact ID deterministically by weighted JD requirement coverage."""
    scores: Dict[str, float] = {f.id: 0.0 for f in store.facts}

    for item in coverage.items:
        for fid in item.fact_ids:
            if fid in scores:
                bonus = float(item.weight) * (1.2 if item.strength == "strong" else 0.9)
                scores[fid] += bonus

    theme_set = set(jd.responsibility_themes)
    for f in store.facts:
        cap_overlap = len(theme_set & set(f.capabilities))
        scores[f.id] += cap_overlap * 2.0
        if f.metrics:
            scores[f.id] += 1.2
        if f.seniority_signal in ("ownership", "leadership"):
            scores[f.id] += 0.8
        # De-prioritize pure AI/Genie items on non-AI Data Engineering JDs
        if not jd.is_ai_heavy:
            if "ai-genai" in f.capabilities or f.domains == ["ai"]:
                scores[f.id] -= 4.5
            # Keep governance/CI-CD/mentoring facts inside Genie subproject positive
            if f.id in ("F-GENIE-002", "F-GENIE-004", "F-GENIE-005"):
                scores[f.id] += 3.5

    return scores


def _build_skill_groups(
    jd: JDProfile, store: FactBankStore
) -> List[PlannedSkillGroup]:
    """Select ONLY evidenced skills linked to at least one fact ID, ordered by JD relevance."""
    evidenced = store.evidenced_skills_with_facts()
    jd_text_lower = " ".join([r.text for r in [*jd.must_have, *jd.nice_to_have]]).lower()

    def skill_priority(skill_name: str) -> Tuple[int, str]:
        ont = store.ontology_by_canonical[skill_name]
        matched = any(c.lower() in jd_text_lower for c in [ont.canonical, *ont.aliases])
        return (0 if matched else 1, skill_name)

    category_order = [
        ("Languages & Compute", "Languages & Spark"),
        ("Data Platforms & Cloud", "Cloud & Data Platforms"),
        ("Data Engineering & Lakehouse", "Data Engineering & Lakehouse"),
        ("Governance & Security", "Governance & Data Quality"),
        ("CI/CD & DevOps", "CI/CD & DevOps"),
        ("Collaboration & Leadership", "Collaboration & Leadership"),
    ]
    if jd.is_ai_heavy:
        category_order.insert(4, ("AI / GenAI", "AI / GenAI"))

    groups: List[PlannedSkillGroup] = []
    for ont_cat, display_label in category_order:
        cat_skills = [
            s
            for s in evidenced
            if store.ontology_by_canonical[s].category == ont_cat
            and (jd.is_ai_heavy or not store.ontology_by_canonical[s].is_ai)
        ]
        # Avoid cluttering pure DE skills row with Docker (legacy containers replaced) unless requested
        if not jd.is_ai_heavy and "docker" not in jd_text_lower:
            cat_skills = [s for s in cat_skills if s != "Docker"]

        if cat_skills:
            cat_skills.sort(key=skill_priority)
            groups.append(PlannedSkillGroup(category_label=display_label, skills=cat_skills))

    return groups


def _determine_section_order(jd: JDProfile, projects_mode: str) -> List[str]:
    """Order sections for experienced candidates; elevate certifications when Azure certs mentioned."""
    order = ["summary", "skills"]
    if jd.mentions_azure_cert:
        order.append("certifications")
    order.append("experience")
    order.append("achievements")
    if projects_mode != "omitted":
        order.append("projects")
    order.append("education")
    if not jd.mentions_azure_cert:
        order.append("certifications")
    return order


def _enforce_budget_and_rules(
    plan: ResumePlan,
    jd: JDProfile,
    fact_scores: Dict[str, float],
    store: FactBankStore,
    max_lines: int = DEFAULT_LINE_BUDGET,
) -> ResumePlan:
    """Enforce deterministic rules: valid fact IDs, Genie/Projects compression, and line budget."""
    valid_ids = set(store.facts_by_id.keys())

    # 1. Strip any unknown fact IDs & deduplicate across sections
    used_ids: set[str] = set()
    for role in plan.roles:
        for sp in role.subprojects:
            cleaned_bullets: List[PlannedBullet] = []
            for pb in sp.bullets:
                if pb.fact_id in valid_ids and pb.fact_id not in used_ids:
                    used_ids.add(pb.fact_id)
                    cleaned_bullets.append(pb)
            sp.bullets = cleaned_bullets

        # Reorder subprojects inside a role by average/total fact relevance score
        role.subprojects.sort(
            key=lambda s: sum(fact_scores.get(b.fact_id, 0.0) for b in s.bullets),
            reverse=True,
        )

    # 2. Enforce Genie & Projects compression on non-AI Data Engineering JDs
    if not jd.is_ai_heavy:
        for role in plan.roles:
            for sp in role.subprojects:
                if sp.subproject_id == "340b_genie_agent" and len(sp.bullets) > 3:
                    sp.bullets.sort(
                        key=lambda b: fact_scores.get(b.fact_id, 0.0), reverse=True
                    )
                    sp.bullets = sp.bullets[:3]
        if plan.projects_mode == "full":
            plan.projects_mode = "compact"
        if plan.projects_mode == "omitted":
            plan.projects = []

    # 3. Cap Key Achievements to at most 3 non-overlapping high-impact items
    plan.achievement_facts = [
        pb for pb in plan.achievement_facts if pb.fact_id in valid_ids and pb.fact_id not in used_ids
    ][:3]
    for pb in plan.achievement_facts:
        used_ids.add(pb.fact_id)

    # 4. Line-budget fit loop: compress variants -> drop lowest-weight bullets -> compact/drop projects
    def current_lines() -> int:
        return estimate_plan_lines(plan, store)

    # Step 4a: switch long -> medium -> short on lowest-scoring items
    all_planned = []
    for role in plan.roles:
        for sp in role.subprojects:
            for pb in sp.bullets:
                all_planned.append(pb)
    all_planned.sort(key=lambda b: fact_scores.get(b.fact_id, 0.0))

    for target_variant in ("medium", "short"):
        if current_lines() <= max_lines:
            break
        for pb in all_planned:
            if current_lines() <= max_lines:
                break
            if target_variant == "medium" and pb.variant == "long":
                pb.variant = "medium"
            elif target_variant == "short" and pb.variant in ("long", "medium"):
                pb.variant = "short"

    # Step 4b: drop achievements if still over budget
    while current_lines() > max_lines and plan.achievement_facts:
        plan.achievement_facts.pop()

    # Step 4c: for non-AI roles, compact/drop projects before dropping experience bullets;
    # for AI-heavy roles, drop lowest-relevance experience bullets first to preserve full AI projects.
    if not jd.is_ai_heavy:
        if current_lines() > max_lines and plan.projects_mode == "full":
            plan.projects_mode = "compact"
        if current_lines() > max_lines and plan.projects_mode == "compact":
            plan.projects_mode = "omitted"
            plan.projects = []
            plan.section_order = [s for s in plan.section_order if s != "projects"]

    # Step 4d: drop lowest-scoring experience bullets (preserving at least min_keep per subproject)
    while current_lines() > max_lines:
        droppable: List[Tuple[float, PlannedSubproject, PlannedBullet]] = []
        for role in plan.roles:
            for sp in role.subprojects:
                min_keep = 1 if (sp.subproject_id == "340b_genie_agent" and not jd.is_ai_heavy) or jd.is_ai_heavy else 2
                if len(sp.bullets) > min_keep:
                    for pb in sp.bullets:
                        droppable.append((fact_scores.get(pb.fact_id, 0.0), sp, pb))
        if not droppable:
            break
        droppable.sort(key=lambda x: x[0])
        _, target_sp, target_pb = droppable[0]
        target_sp.bullets.remove(target_pb)

    if jd.is_ai_heavy and current_lines() > max_lines:
        for proj in plan.projects:
            for pb in proj.bullets:
                pb.variant = "short"
        while current_lines() > max_lines:
            p_droppable = [
                (fact_scores.get(pb.fact_id, 0.0), proj, pb)
                for proj in plan.projects
                if len(proj.bullets) > 2
                for pb in proj.bullets
            ]
            if not p_droppable:
                break
            p_droppable.sort(key=lambda x: x[0])
            _, t_proj, t_pb = p_droppable[0]
            t_proj.bullets.remove(t_pb)

        if current_lines() > max_lines:
            plan.projects_mode = "compact"

    plan.estimated_lines = current_lines()
    return plan


def build_deterministic_plan(
    jd: JDProfile,
    coverage: CoverageMap,
    store: FactBankStore,
    max_lines: int = DEFAULT_LINE_BUDGET,
) -> ResumePlan:
    """Build an optimal line-budgeted ResumePlan strictly from verified facts."""
    fact_scores = score_facts_for_jd(jd, coverage, store)

    # Select top 2 cross-role/achievement bullets (avoiding duplicating experience bullets)
    # Use F-CAREER-001 ($5M savings), F-CAREER-002 (Jan 2026 promotion), and top non-duplicating win
    achievement_candidates = ["F-CAREER-001", "F-CAREER-002"]
    if jd.is_ai_heavy:
        achievement_candidates.append("F-GENIE-003")
    else:
        achievement_candidates.append("F-DECOM-002")

    achievement_facts = [
        PlannedBullet(fact_id=fid, variant="short")
        for fid in achievement_candidates
        if fid in store.facts_by_id
    ]
    reserved_ids = {b.fact_id for b in achievement_facts}

    roles_plan: List[PlannedRole] = []
    for role_meta in store.static_profile["experience_roles"]:
        role_id = role_meta["role_id"]
        sub_plans: List[PlannedSubproject] = []
        for sp_meta in role_meta["subprojects"]:
            sp_id = sp_meta["subproject_id"]
            sp_facts = [
                f for f in store.facts
                if f.role_id == role_id and f.project_id == sp_id and f.id not in reserved_ids
            ]
            # Sort by score descending, keeping natural order as tiebreaker
            sp_facts.sort(key=lambda f: fact_scores.get(f.id, 0.0), reverse=True)

            if not jd.is_ai_heavy and sp_id == "340b_genie_agent":
                sp_facts = sp_facts[:3]
            elif not jd.is_ai_heavy and sp_id == "pocos_decommission_automation":
                sp_facts = sp_facts[:3]

            bullets = [
                PlannedBullet(
                    fact_id=f.id,
                    variant="medium" if fact_scores.get(f.id, 0.0) >= 3.0 else "short",
                )
                for f in sp_facts
            ]
            sub_plans.append(
                PlannedSubproject(subproject_id=sp_id, title=sp_meta["title"], bullets=bullets)
            )
        roles_plan.append(PlannedRole(role_id=role_id, subprojects=sub_plans))

    # Projects: full for AI-heavy JDs, omitted for pure Data Engineering JDs
    projects_mode = "full" if jd.is_ai_heavy else "omitted"
    planned_projects: List[PlannedProject] = []
    if projects_mode == "full":
        for p_meta in store.static_profile["projects"]:
            pid = p_meta["project_id"]
            p_facts = [f for f in store.facts if f.project_id == pid]
            planned_projects.append(
                PlannedProject(
                    project_id=pid,
                    title=p_meta["title"],
                    stack=p_meta["stack"],
                    bullets=[PlannedBullet(fact_id=f.id, variant="medium") for f in p_facts],
                )
            )

    headline_keywords = [p for p in jd.ats_phrases[:4]] or ["Databricks", "PySpark", "Azure Data Factory", "ADLS"]
    section_order = _determine_section_order(jd, projects_mode)
    skill_groups = _build_skill_groups(jd, store)

    plan = ResumePlan(
        section_order=section_order,
        headline_keywords=headline_keywords,
        achievement_facts=achievement_facts,
        skill_groups=skill_groups,
        roles=roles_plan,
        projects_mode=projects_mode,
        projects=planned_projects,
    )
    return _enforce_budget_and_rules(plan, jd, fact_scores, store, max_lines=max_lines)


def plan_resume(
    jd: JDProfile,
    coverage: CoverageMap,
    store: FactBankStore,
    *,
    api_key: Optional[str] = None,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    use_responses_api: Optional[bool] = None,
    max_lines: int = DEFAULT_LINE_BUDGET,
    client: Optional[OpenAI] = None,
) -> Tuple[ResumePlan, Optional[LLMStageLog]]:
    """Stage C: Plan selection and ordering with deterministic budget & compression enforcement."""
    base_plan = build_deterministic_plan(jd, coverage, store, max_lines=max_lines)
    if not api_key and client is None:
        return base_plan, None

    fact_scores = score_facts_for_jd(jd, coverage, store)
    fact_summary = [
        {
            "id": f.id,
            "role_id": f.role_id,
            "project_id": f.project_id,
            "score": round(fact_scores.get(f.id, 0.0), 2),
            "skills": f.skills,
            "capabilities": f.capabilities,
            "raw": f.raw,
        }
        for f in store.facts
    ]

    sys_prompt = (
        "You are a resume content planner. Select and order ONLY existing fact IDs from the fact bank "
        "to maximize shortlisting for the target JD within the 2-page line budget. "
        "Do NOT rewrite text. For pure data-engineering JDs (is_ai_heavy=false), put 340B Automation "
        "before 340B Genie, keep Genie to <=3 bullets (focusing on Unity Catalog metadata, GitHub CI/CD, mentoring), "
        "and set projects_mode='omitted' (or 'compact'). Preserve every skill_groups entry using only evidenced skills."
    )
    usr_prompt = (
        f"JD PROFILE:\n{jd.model_dump_json()}\n\n"
        f"BASELINE PLAN (you may reorder/adjust variants using only valid fact IDs):\n{base_plan.model_dump_json()}\n\n"
        f"AVAILABLE FACTS:\n{json_dumps_compact(fact_summary)}"
    )

    llm_plan, log = call_structured_openai(
        stage="stage_c_planner",
        response_model=ResumePlan,
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
        api_key=api_key or "",
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        temperature=0.0,
        client=client,
    )

    # Re-attach authoritative evidenced skill groups & titles, then enforce deterministic budget rules
    llm_plan.skill_groups = base_plan.skill_groups
    llm_plan.section_order = base_plan.section_order
    # Ensure static subproject/project titles stay intact
    title_lookup = {
        sp["subproject_id"]: sp["title"]
        for r in store.static_profile["experience_roles"]
        for sp in r["subprojects"]
    }
    for role in llm_plan.roles:
        for sp in role.subprojects:
            sp.title = title_lookup.get(sp.subproject_id, sp.title)

    enforced = _enforce_budget_and_rules(llm_plan, jd, fact_scores, store, max_lines=max_lines)
    return enforced, log


def json_dumps_compact(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
