"""Stage C: Line-budgeted Selector / Planner with Q1-Q5 placement, subproject routing, and 6x>=3 skills."""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

from openai import OpenAI

from src.fact_bank import FactBankStore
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

# Two-page budget at >=10pt Calibri with >=0.55in margins (~50-52 lines/page = ~100-104 lines)
DEFAULT_LINE_BUDGET = 104
TARGET_MIN_LINES_TWO_PAGE = 90
MAX_CHARS_PER_LINE_10PT = 92

GENIE_NON_AI_TITLE = "340B CE Portal: Curated Data Product on Unity Catalog"
GENIE_AI_TITLE = "340B CE Portal - Genie Agent (Agentic AI)"


def estimate_text_lines(text: str, chars_per_line: int = MAX_CHARS_PER_LINE_10PT) -> int:
    """Conservative line count estimate for a 10pt Calibri bullet/paragraph."""
    return max(1, math.ceil(len(text.strip()) / chars_per_line))


def estimate_plan_lines(plan: ResumePlan, store: FactBankStore) -> int:
    """Estimate total rendered lines across all sections of a ResumePlan."""
    lines = 5  # Header
    if "summary" in plan.section_order:
        lines += 6
    if "achievements" in plan.section_order and plan.achievement_facts:
        lines += 2
        for pb in plan.achievement_facts:
            fact = store.facts_by_id.get(pb.fact_id)
            if fact:
                lines += estimate_text_lines(getattr(fact.variants, pb.variant))
    if "skills" in plan.section_order:
        lines += 2 + sum(
            estimate_text_lines(f"{g.category_label}: {', '.join(g.skills)}", 94)
            for g in plan.skill_groups
        )
    if "experience" in plan.section_order:
        lines += 2
        for role in plan.roles:
            lines += 3
            for sp in role.subprojects:
                if sp.bullets:
                    lines += 2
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
        certs = plan.certifications_list or store.static_profile.get("certifications", [])
        lines += 2 + len(certs)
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
        if not jd.is_ai_heavy:
            if "ai-genai" in f.capabilities or f.domains == ["ai"]:
                scores[f.id] -= 4.5
            # Keep governance/CI-CD/mentoring/ingestion/production data product facts valuable for DE
            if f.id in ("F-GENIE-001", "F-GENIE-002", "F-GENIE-004", "F-GENIE-005"):
                scores[f.id] += 4.0
            if f.id == "F-GENIE-003":
                scores[f.id] += 3.0  # Production data product (150+ users)

    return scores


def _build_skill_groups(
    jd: JDProfile, store: FactBankStore
) -> List[PlannedSkillGroup]:
    """Build 6 clean skill rows, each with >= 3 evidenced skills linked to verified facts."""
    evidenced = set(store.evidenced_skills_with_facts().keys())
    jd_text_lower = " ".join([r.text for r in [*jd.must_have, *jd.nice_to_have]]).lower()

    def skill_priority(skill_name: str) -> Tuple[int, str]:
        ont = store.ontology_by_canonical[skill_name]
        matched = any(c.lower() in jd_text_lower for c in [ont.canonical, *ont.aliases])
        return (0 if matched else 1, skill_name)

    # Curated 6-group partition so every row contains >= 4 evidenced skills
    if jd.is_ai_heavy:
        buckets: List[Tuple[str, List[str]]] = [
            ("Languages & Compute", ["Python", "PySpark", "Spark SQL", "SQL"]),
            ("Azure & Databricks", ["Azure Databricks", "Databricks Workflows", "Azure Data Factory", "ADLS Gen2"]),
            ("AI / GenAI & Agents", ["Agentic AI", "Databricks Genie", "LLM Integration", "AI Agents", "Embeddings", "MCP", "Supabase", "REST APIs"]),
            ("Lakehouse & Data Engineering", ["Delta Lake", "Medallion Architecture", "ETL/ELT Pipelines", "Dimensional Modelling", "Performance & Query Optimization"]),
            ("Governance & Data Quality", ["Unity Catalog", "Data Governance", "Data Quality", "Data Validation"]),
            ("DevOps & Collaboration", ["GitHub", "GitHub Actions", "Stakeholder Management", "Mentoring", "KT Sessions"]),
        ]
    else:
        buckets = [
            ("Languages & Compute", ["PySpark", "Spark SQL", "SQL", "Python"]),
            ("Azure & Databricks", ["Azure Databricks", "Databricks Workflows", "Azure Data Factory", "ADLS Gen2"]),
            (
                "Lakehouse & Data Engineering",
                [
                    "Delta Lake",
                    "Medallion Architecture",
                    "ETL/ELT Pipelines",
                    "Dimensional Modelling",
                    "Slowly Changing Dimensions",
                    "Partitioning",
                    "Data Warehousing",
                    "Performance & Query Optimization",
                ],
            ),
            ("Governance & Data Quality", ["Unity Catalog", "Data Governance", "Data Quality", "Data Validation"]),
            ("Migration & DevOps", ["Oracle", "Teradata", "Data Migration", "GitHub", "GitHub Actions"]),
            (
                "Collaboration & Leadership",
                [
                    "Stakeholder Management",
                    "Cross-functional Coordination",
                    "Onshore-Offshore Collaboration",
                    "Mentoring",
                    "KT Sessions",
                ],
            ),
        ]

    groups: List[PlannedSkillGroup] = []
    for label, candidates in buckets:
        valid = [s for s in candidates if s in evidenced]
        if len(valid) >= 3:
            valid.sort(key=skill_priority)
            groups.append(PlannedSkillGroup(category_label=label, skills=valid))
    return groups


def _build_ordered_certifications(jd: JDProfile, store: FactBankStore) -> List[str]:
    """Q5: Order certifications by JD relevance; condense non-DE certs into one compact line for pure DE JDs."""
    if jd.is_ai_heavy:
        return [
            "Microsoft Certified: Azure AI Engineer Associate (AI-102)",
            "Agentic AI Certification — IIT Madras (Ongoing)",
            "Microsoft Certified: Azure Data Engineer Associate (DP-203)",
            "Microsoft Certified: Power BI Data Analyst (PL-300)",
        ]
    return [
        "Microsoft Certified: Azure Data Engineer Associate (DP-203)",
        "Also: Azure AI Engineer (AI-102), Power BI Data Analyst (PL-300), Agentic AI (IIT Madras, Ongoing)",
    ]


def _determine_section_order(jd: JDProfile, projects_mode: str) -> List[str]:
    """Q3: Place achievements near top (right after Summary); elevate certifications if Azure certs mentioned."""
    order = ["summary", "achievements", "skills"]
    if jd.mentions_azure_cert:
        order.append("certifications")
    order.append("experience")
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
    """Enforce deterministic rules: valid IDs, Q2 CI/CD routing, Q3 achievements, Q5 decomm cap, line budget."""
    valid_ids = set(store.facts_by_id.keys())

    # 1. Deduplicate fact IDs across experience bullets (note: 1 achievement may share a metric/fact up to cap 2)
    seen_exp_ids: set[str] = set()
    for role in plan.roles:
        for sp in role.subprojects:
            cleaned: List[PlannedBullet] = []
            for pb in sp.bullets:
                if pb.fact_id in valid_ids and pb.fact_id not in seen_exp_ids:
                    seen_exp_ids.add(pb.fact_id)
                    cleaned.append(pb)
            sp.bullets = cleaned

        role.subprojects.sort(
            key=lambda s: sum(fact_scores.get(b.fact_id, 0.0) for b in s.bullets),
            reverse=True,
        )

    # 2. Q2 & Q5 rules for non-AI Data Engineering JDs
    if not jd.is_ai_heavy:
        for role in plan.roles:
            sp_map = {sp.subproject_id: sp for sp in role.subprojects}
            if "340b_automation" in sp_map and "340b_genie_agent" in sp_map:
                auto_sp = sp_map["340b_automation"]
                genie_sp = sp_map["340b_genie_agent"]
                # Move CI/CD & Mentoring out of Genie into 340b_automation
                moved = [b for b in genie_sp.bullets if b.fact_id in ("F-GENIE-004", "F-GENIE-005")]
                if moved:
                    genie_sp.bullets = [b for b in genie_sp.bullets if b.fact_id not in ("F-GENIE-004", "F-GENIE-005")]
                    existing_auto = {b.fact_id for b in auto_sp.bullets}
                    for m_pb in moved:
                        if m_pb.fact_id not in existing_auto:
                            auto_sp.bullets.append(m_pb)
                genie_sp.title = GENIE_NON_AI_TITLE
                genie_sp.bullets.sort(key=lambda b: fact_scores.get(b.fact_id, 0.0), reverse=True)
                genie_sp.bullets = genie_sp.bullets[:3]

            if "pocos_decommission_automation" in sp_map:
                dec_sp = sp_map["pocos_decommission_automation"]
                dec_sp.bullets.sort(key=lambda b: fact_scores.get(b.fact_id, 0.0), reverse=True)
                dec_sp.bullets = dec_sp.bullets[:2]

        if plan.projects_mode == "full":
            plan.projects_mode = "compact"
        if plan.projects_mode == "omitted":
            plan.projects = []

    # 3. Cap Key Achievements to 3 max
    plan.achievement_facts = [
        pb for pb in plan.achievement_facts if pb.fact_id in valid_ids
    ][:3]

    # 4. Line-budget fit loop (trim only if over max_lines)
    def current_lines() -> int:
        return estimate_plan_lines(plan, store)

    all_planned = [
        pb
        for role in plan.roles
        for sp in role.subprojects
        for pb in sp.bullets
    ]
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

    if not jd.is_ai_heavy:
        if current_lines() > max_lines and plan.projects_mode == "full":
            plan.projects_mode = "compact"
        if current_lines() > max_lines and plan.projects_mode == "compact":
            plan.projects_mode = "omitted"
            plan.projects = []
            plan.section_order = [s for s in plan.section_order if s != "projects"]

    while current_lines() > max_lines:
        droppable: List[Tuple[float, PlannedSubproject, PlannedBullet]] = []
        for role in plan.roles:
            for sp in role.subprojects:
                min_keep = 1 if (sp.subproject_id in ("340b_genie_agent", "pocos_decommission_automation") and not jd.is_ai_heavy) or jd.is_ai_heavy else 2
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

    # Q3: Top 3 achievements near top of Page 1
    if jd.is_ai_heavy:
        achievement_candidates = ["F-GENIE-003", "F-340B-002", "F-CAREER-001"]
    else:
        # Compare 100M+ SQL tuning (F-POCOS-006) vs 150+ users production product (F-GENIE-003)
        third_ach = (
            "F-POCOS-006"
            if fact_scores.get("F-POCOS-006", 0.0) >= fact_scores.get("F-GENIE-003", 0.0)
            else "F-GENIE-003"
        )
        achievement_candidates = ["F-340B-002", "F-CAREER-001", third_ach]

    achievement_facts = [
        PlannedBullet(fact_id=fid, variant="short")
        for fid in achievement_candidates
        if fid in store.facts_by_id
    ]

    roles_plan: List[PlannedRole] = []
    for role_meta in store.static_profile["experience_roles"]:
        role_id = role_meta["role_id"]
        sub_plans: List[PlannedSubproject] = []
        for sp_meta in role_meta["subprojects"]:
            sp_id = sp_meta["subproject_id"]
            sp_facts = [
                f for f in store.facts
                if f.role_id == role_id and f.project_id == sp_id
            ]
            # Q2: Move CI/CD (F-GENIE-004) & Mentoring (F-GENIE-005) under 340B Automation for non-AI DE JDs
            if not jd.is_ai_heavy and role_id == "optum_senior_de":
                if sp_id == "340b_automation":
                    extra = [f for f in store.facts if f.id in ("F-GENIE-004", "F-GENIE-005")]
                    sp_facts.extend(extra)
                elif sp_id == "340b_genie_agent":
                    sp_facts = [f for f in sp_facts if f.id not in ("F-GENIE-004", "F-GENIE-005")]

            sp_facts.sort(key=lambda f: fact_scores.get(f.id, 0.0), reverse=True)

            if not jd.is_ai_heavy and sp_id == "340b_genie_agent":
                sp_facts = sp_facts[:3]
            elif not jd.is_ai_heavy and sp_id == "pocos_decommission_automation":
                # Q5: Keep at most 2 bullets (F-DECOM-002 chargeback automation + F-DECOM-004 metadata standards)
                sp_facts = [f for f in sp_facts if f.id in ("F-DECOM-002", "F-DECOM-004")][:2]

            sp_title = sp_meta["title"]
            if sp_id == "340b_genie_agent":
                sp_title = GENIE_AI_TITLE if jd.is_ai_heavy else GENIE_NON_AI_TITLE

            bullets = [
                PlannedBullet(
                    fact_id=f.id,
                    variant="medium" if fact_scores.get(f.id, 0.0) >= 3.0 else "short",
                )
                for f in sp_facts
            ]
            sub_plans.append(
                PlannedSubproject(subproject_id=sp_id, title=sp_title, bullets=bullets)
            )
        roles_plan.append(PlannedRole(role_id=role_id, subprojects=sub_plans))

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
    certs_list = _build_ordered_certifications(jd, store)

    plan = ResumePlan(
        section_order=section_order,
        headline_keywords=headline_keywords,
        achievement_facts=achievement_facts,
        skill_groups=skill_groups,
        roles=roles_plan,
        projects_mode=projects_mode,
        projects=planned_projects,
        certifications_list=certs_list,
    )
    return _enforce_budget_and_rules(plan, jd, fact_scores, store, max_lines=max_lines)


def get_readd_candidates(
    jd: JDProfile,
    coverage: CoverageMap,
    current_plan: ResumePlan,
    store: FactBankStore,
) -> List[Tuple[str, str, str, float]]:
    """Return ranked (fact_id, role_id, target_subproject_id, score) of omitted high-value facts for Q1 two-way fit."""
    fact_scores = score_facts_for_jd(jd, coverage, store)
    present_exp_ids = {
        pb.fact_id
        for role in current_plan.roles
        for sp in role.subprojects
        for pb in sp.bullets
    }
    candidates: List[Tuple[str, str, str, float]] = []
    for f in store.facts:
        if f.role_id == "independent_projects" or f.project_id == "cross_role_impact":
            continue
        if f.id in present_exp_ids:
            continue
        target_sp = f.project_id
        if not jd.is_ai_heavy and f.id in ("F-GENIE-004", "F-GENIE-005"):
            target_sp = "340b_automation"
        candidates.append((f.id, f.role_id, target_sp, fact_scores.get(f.id, 0.0)))

    # Prefer F-GENIE-001, F-GENIE-003, F-POCOS-*, and cap decommission at <= 2
    candidates.sort(key=lambda item: item[3], reverse=True)
    return candidates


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
        "Do NOT rewrite text. For non-AI data-engineering JDs (is_ai_heavy=false): "
        "(1) put 340B Automation before 340B CE Portal; "
        "(2) route F-GENIE-004 (CI/CD) and F-GENIE-005 (Mentoring) under 340b_automation; "
        "(3) title 340b_genie_agent as '340B CE Portal: Curated Data Product on Unity Catalog' with <=3 bullets; "
        "(4) cap pocos_decommission_automation to <=2 bullets; "
        "(5) keep projects_mode='omitted' unless space remains. Keep achievements to <=3 facts."
    )
    usr_prompt = (
        f"JD PROFILE:\n{jd.model_dump_json()}\n\n"
        f"BASELINE PLAN:\n{base_plan.model_dump_json()}\n\n"
        f"AVAILABLE FACTS:\n{json.dumps(fact_summary, ensure_ascii=False, separators=(',', ':'))}"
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

    llm_plan.skill_groups = base_plan.skill_groups
    llm_plan.section_order = base_plan.section_order
    llm_plan.certifications_list = base_plan.certifications_list
    enforced = _enforce_budget_and_rules(llm_plan, jd, fact_scores, store, max_lines=max_lines)
    return enforced, log
