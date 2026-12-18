"""Stage D: Truth-locked Resume Writer with deterministic fallback and Stage E repair loop."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from openai import OpenAI

from src.fact_bank import FactBankStore
from src.llm_client import call_structured_openai
from src.schemas import (
    CoverageMap,
    DraftResumeContent,
    JDProfile,
    LLMStageLog,
    PlannedBullet,
    ResumePlan,
    VerificationReport,
    WrittenProject,
    WrittenRole,
    WrittenSentence,
    WrittenSkillRow,
    WrittenSubproject,
)
from src.verifier import verify_draft_resume

WRITER_SYSTEM_PROMPT = """You are a senior technical resume writer optimizing a candidate's resume for ONE specific job without a single false claim.

MANDATORY RULES:
1. FACTS LOCK: Use ONLY the facts provided in `PLANNED FACTS`. Every WrittenSentence MUST include exact `source_fact_ids` from the provided facts. NEVER invent numbers, tools, employers, dates, or certifications.
2. EXPERIENCE YEARS: State years strictly as "4.5 years" (NEVER "5+" or "5 years").
3. HONEST BRIDGES (only when backed by cited facts):
   - "metadata management (Unity Catalog)" <- Unity Catalog governance (F-GENIE-002) or naming standards (F-DECOM-004).
   - "monitoring and troubleshooting" / "observable pipeline" <- F-340B-003 or F-POCOS-008.
   - "operational reliability" / "production-grade" <- F-340B-003, F-POCOS-001, F-POCOS-005, F-DECOM-001.
   - "secure data handling" / "data governance" <- F-GENIE-002, F-POCOS-008, F-POCOS-009.
   - "relationship management" / "technology, governance, and business partners" <- F-POCOS-001, F-POCOS-005, F-POCOS-009.
   - "legacy platforms" -> name Oracle (F-340B-001) or Teradata (F-POCOS-007); NEVER mention Netezza, Informatica, PL/SQL, Kafka, streaming, Autosys, Snowflake, or Pinecone.
4. SUMMARY (3 to 4 crisp sentences):
   - Sentence 1: Role identity + "4.5 years" + core stack matching JD top must-haves (cite fact IDs for every tool named).
   - Sentence 2: Architecture & scale win (1-2 metrics, e.g., $5M or 100M+ or 70%—never repeat any metric >2 times across the entire resume).
   - Sentence 3: Governance, data quality, monitoring/troubleshooting, and cross-team collaboration.
5. BULLETS (1 to 2 lines, <=185 chars each):
   - Impact-first (Action verb + What + How + Result), varied strong leading verbs (NO duplicate leading verbs within a subproject).
   - Zero first-person pronouns ("I", "my", "we"), zero "responsible for", zero filler ("results-driven", "passionate", "dynamic").
   - Max 2 `**bold**` spans per bullet.
   - Do NOT repeat identical text across Summary, Achievements, and Experience.
6. HEADLINE: "<JD Role Title> | <Top 3-4 evidenced JD skills>" (e.g., "Data Engineer | Databricks | PySpark | Azure Data Factory | ADLS")."""


def _deterministic_summary_sentences(
    jd: JDProfile, store: FactBankStore
) -> List[WrittenSentence]:
    """Build 3 verified summary sentences strictly linked to real fact IDs."""
    years = store.static_profile.get("experience_years_display", "4.5 years")
    if jd.is_ai_heavy:
        return [
            WrittenSentence(
                text=(
                    f"Senior Data Engineer with {years} of experience building production Azure Databricks, "
                    f"PySpark, Spark SQL, SQL, ADF, and ADLS Gen2 lakehouse pipelines alongside Agentic AI solutions."
                ),
                source_fact_ids=["F-340B-001", "F-340B-002", "F-340B-004", "F-GENIE-001", "F-GENIE-002", "F-POCOS-006"],
            ),
            WrittenSentence(
                text=(
                    "Delivered a production Databricks Genie agent for 150+ daily active users governed by Unity Catalog "
                    "and improved 340B pipeline speed by 70% using Delta Lake medallion architecture."
                ),
                source_fact_ids=["F-GENIE-002", "F-GENIE-003", "F-340B-002", "F-340B-004"],
            ),
            WrittenSentence(
                text=(
                    "Proven track record in data quality validation, GitHub Actions CI/CD automation, "
                    "mentoring engineers, and partnering with governance and business stakeholders."
                ),
                source_fact_ids=["F-340B-006", "F-GENIE-004", "F-GENIE-005", "F-POCOS-005", "F-POCOS-009"],
            ),
        ]

    return [
        WrittenSentence(
            text=(
                f"Data Engineer with {years} of experience building and supporting production-grade Azure Databricks, "
                f"PySpark, Spark SQL, SQL, Azure Data Factory (ADF), and ADLS lakehouse pipelines."
            ),
            source_fact_ids=["F-340B-001", "F-340B-002", "F-340B-004", "F-POCOS-001", "F-POCOS-006"],
        ),
        WrittenSentence(
            text=(
                "Engineered Bronze-Silver-Gold Delta Lake medallion architectures, dimensional models with SCD and MERGE, "
                "legacy Oracle/Teradata migrations, and SQL tuning across 100M+ record enterprise datasets."
            ),
            source_fact_ids=["F-340B-001", "F-340B-004", "F-340B-005", "F-POCOS-006", "F-POCOS-007"],
        ),
        WrittenSentence(
            text=(
                "Experienced in observable pipeline monitoring, troubleshooting, data quality controls, "
                "Unity Catalog metadata management, secure data handling, and partnering with governance and business teams."
            ),
            source_fact_ids=["F-340B-003", "F-340B-006", "F-GENIE-002", "F-POCOS-005", "F-POCOS-008", "F-POCOS-009"],
        ),
    ]


def _make_headline(jd: JDProfile, plan: ResumePlan, store: FactBankStore) -> str:
    """Build an honest, JD-tailored top headline from evidenced skills."""
    evidenced = set(store.evidenced_skills_with_facts().keys())
    role_title = jd.role_title.strip() or "Data Engineer"
    # Keep role title concise without "CIBC India" prefix if present
    if "india" in role_title.lower() and "-" in role_title:
        role_title = role_title.split("-")[-1].strip()
    top_tags = []
    preferred = (
        ["Azure Databricks", "PySpark", "Azure Data Factory", "ADLS Gen2", "Delta Lake"]
        if not jd.is_ai_heavy
        else ["Azure Databricks", "Agentic AI", "PySpark", "Unity Catalog"]
    )
    for tag in preferred:
        if tag in evidenced:
            short_tag = {"Azure Databricks": "Databricks", "ADLS Gen2": "ADLS"}.get(tag, tag)
            if short_tag not in top_tags:
                top_tags.append(short_tag)
    return " | ".join([role_title, *top_tags[:4]])


def _select_fact_variant_text(pb: PlannedBullet, store: FactBankStore) -> WrittenSentence:
    fact = store.facts_by_id[pb.fact_id]
    text = getattr(fact.variants, pb.variant)
    return WrittenSentence(text=text, source_fact_ids=[fact.id])


def write_resume_deterministic(
    jd: JDProfile,
    plan: ResumePlan,
    store: FactBankStore,
) -> DraftResumeContent:
    """Deterministic draft writer backed 100% by curated fact_bank variants."""
    headline = _make_headline(jd, plan, store)
    summary_sentences = _deterministic_summary_sentences(jd, store)
    achievements = [_select_fact_variant_text(pb, store) for pb in plan.achievement_facts]
    skill_rows = [
        WrittenSkillRow(category_label=g.category_label, skills=list(g.skills))
        for g in plan.skill_groups
    ]

    roles: List[WrittenRole] = []
    for r in plan.roles:
        subprojects: List[WrittenSubproject] = []
        for sp in r.subprojects:
            bullets = [_select_fact_variant_text(pb, store) for pb in sp.bullets]
            subprojects.append(WrittenSubproject(subproject_id=sp.subproject_id, bullets=bullets))
        roles.append(WrittenRole(role_id=r.role_id, subprojects=subprojects))

    projects_compact_line = None
    projects: List[WrittenProject] = []
    if plan.projects_mode == "compact":
        projects_compact_line = WrittenSentence(
            text="Independent AI/Python Projects: Built GPT-assisted health analysis tool (REST APIs, Supabase, MCP) and autonomous multi-agent workflow.",
            source_fact_ids=["F-PROJ-HEALTH-001", "F-PROJ-HEALTH-002", "F-PROJ-HEALTH-003", "F-PROJ-YT-001"],
        )
    elif plan.projects_mode == "full":
        for p in plan.projects:
            projects.append(
                WrittenProject(
                    project_id=p.project_id,
                    bullets=[_select_fact_variant_text(pb, store) for pb in p.bullets],
                )
            )

    return DraftResumeContent(
        headline=headline,
        summary_sentences=summary_sentences,
        achievements=achievements,
        skill_rows=skill_rows,
        roles=roles,
        projects_compact_line=projects_compact_line,
        projects=projects,
    )


def _apply_fallback_for_violations(
    draft: DraftResumeContent,
    report: VerificationReport,
    plan: ResumePlan,
    store: FactBankStore,
) -> Tuple[DraftResumeContent, List[str]]:
    """Replace any still-failing bullets/summary with verified fact_bank text."""
    fallback_locs: List[str] = []
    bad_locs = {v.location for v in report.violations if v.severity == "hard"}

    # Fallback summary if any summary sentence or global metric cap failed
    if any(loc.startswith("summary") for loc in bad_locs) or "global" in bad_locs:
        fallback_locs.append("summary")
        draft.summary_sentences = _deterministic_summary_sentences(
            JDProfile(role_title="Data Engineer", company="", seniority="Senior", domain="enterprise"),
            store,
        )

    if "headline" in bad_locs:
        fallback_locs.append("headline")
        draft.headline = store.static_profile["default_headline"]

    # Fallback individual bullets via fact_bank medium/short text
    plan_lookup: Dict[str, str] = {}
    for pb in plan.achievement_facts:
        plan_lookup[pb.fact_id] = getattr(store.facts_by_id[pb.fact_id].variants, pb.variant)
    for role in plan.roles:
        for sp in role.subprojects:
            for pb in sp.bullets:
                plan_lookup[pb.fact_id] = getattr(store.facts_by_id[pb.fact_id].variants, pb.variant)
    for proj in plan.projects:
        for pb in proj.bullets:
            plan_lookup[pb.fact_id] = getattr(store.facts_by_id[pb.fact_id].variants, pb.variant)

    def _safe_replace(sent: WrittenSentence, loc: str) -> WrittenSentence:
        if loc in bad_locs and sent.source_fact_ids:
            fid = sent.source_fact_ids[0]
            if fid in store.facts_by_id:
                fallback_locs.append(loc)
                return WrittenSentence(
                    text=plan_lookup.get(fid, store.facts_by_id[fid].raw),
                    source_fact_ids=[fid],
                )
        return sent

    draft.achievements = [
        _safe_replace(s, f"achievements[{i}]") for i, s in enumerate(draft.achievements)
    ]
    for role in draft.roles:
        for sp in role.subprojects:
            sp.bullets = [
                _safe_replace(b, f"experience.{role.role_id}.{sp.subproject_id}[{i}]")
                for i, b in enumerate(sp.bullets)
            ]
    for proj in draft.projects:
        proj.bullets = [
            _safe_replace(b, f"projects.{proj.project_id}[{i}]")
            for i, b in enumerate(proj.bullets)
        ]

    # Always lock skill_rows strictly to plan.skill_groups (already evidenced-only)
    draft.skill_rows = [
        WrittenSkillRow(category_label=g.category_label, skills=list(g.skills))
        for g in plan.skill_groups
    ]
    return draft, fallback_locs


def write_and_verify_resume(
    jd: JDProfile,
    coverage: CoverageMap,
    plan: ResumePlan,
    store: FactBankStore,
    *,
    api_key: Optional[str] = None,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    use_responses_api: Optional[bool] = None,
    client: Optional[OpenAI] = None,
) -> Tuple[DraftResumeContent, VerificationReport, List[LLMStageLog]]:
    """Stage D + Stage E loop: write tailored draft, verify deterministically, repair up to 2x, fallback."""
    stage_logs: List[LLMStageLog] = []

    if not api_key and client is None:
        draft = write_resume_deterministic(jd, plan, store)
        report = verify_draft_resume(draft, store)
        return draft, report, stage_logs

    # Gather only planned facts to minimize tokens and prevent distraction
    planned_fact_ids: List[str] = [b.fact_id for b in plan.achievement_facts]
    for r in plan.roles:
        for sp in r.subprojects:
            planned_fact_ids.extend(b.fact_id for b in sp.bullets)
    for p in plan.projects:
        planned_fact_ids.extend(b.fact_id for b in p.bullets)

    planned_facts_payload = [
        store.facts_by_id[fid].model_dump(exclude={"variants"})
        for fid in dict.fromkeys(planned_fact_ids)
        if fid in store.facts_by_id
    ]
    # Also include summary-eligible facts for summary citations
    summary_context_facts = [
        {
            "id": f.id,
            "raw": f.raw,
            "skills": f.skills,
            "capabilities": f.capabilities,
            "metrics": [m.model_dump() for m in f.metrics],
        }
        for f in store.facts
        if f.id in set(planned_fact_ids) or f.id in ("F-340B-001", "F-340B-004", "F-340B-005", "F-POCOS-006", "F-POCOS-007")
    ]

    user_prompt = (
        f"JD PROFILE:\n{jd.model_dump_json()}\n\n"
        f"RESUME PLAN (follow exact structure, role/subproject order, and evidenced skill_groups):\n{plan.model_dump_json()}\n\n"
        f"PLANNED FACTS (cite exact IDs in source_fact_ids):\n{summary_context_facts}"
    )

    draft, log = call_structured_openai(
        stage="stage_d_writer",
        response_model=DraftResumeContent,
        system_prompt=WRITER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        api_key=api_key or "",
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        temperature=0.15,
        client=client,
    )
    stage_logs.append(log)

    # Enforce authoritative evidenced skill rows before verifying
    draft.skill_rows = [
        WrittenSkillRow(category_label=g.category_label, skills=list(g.skills))
        for g in plan.skill_groups
    ]
    report = verify_draft_resume(draft, store)

    # Up to 2 Stage E repair passes if hard violations occurred
    repaired_locs: List[str] = []
    for attempt in range(1, 3):
        if report.passed:
            break
        violation_text = "\n".join(
            f"- [{v.rule}] {v.location}: {v.message} (facts={v.fact_ids})"
            for v in report.violations
        )
        repaired_locs.extend(v.location for v in report.violations)
        repair_prompt = (
            f"Your previous draft had deterministic verification failures:\n{violation_text}\n\n"
            f"PREVIOUS DRAFT:\n{draft.model_dump_json()}\n\n"
            f"PLANNED FACTS:\n{summary_context_facts}\n\n"
            "Fix ONLY the violating lines while strictly preserving all fact IDs, numbers, skills, "
            "and varied strong action verbs."
        )
        draft, rep_log = call_structured_openai(
            stage=f"stage_e_repair_{attempt}",
            response_model=DraftResumeContent,
            system_prompt=WRITER_SYSTEM_PROMPT,
            user_prompt=repair_prompt,
            api_key=api_key or "",
            model=model,
            base_url=base_url,
            use_responses_api=use_responses_api,
            temperature=0.0,
            client=client,
        )
        stage_logs.append(rep_log)
        draft.skill_rows = [
            WrittenSkillRow(category_label=g.category_label, skills=list(g.skills))
            for g in plan.skill_groups
        ]
        report = verify_draft_resume(draft, store)

    fell_back_locs: List[str] = []
    if not report.passed:
        draft, fell_back_locs = _apply_fallback_for_violations(draft, report, plan, store)
        report = verify_draft_resume(draft, store)

    report.repaired_locations = list(dict.fromkeys(repaired_locs))
    report.fell_back_to_raw_locations = list(dict.fromkeys(fell_back_locs))
    return draft, report, stage_logs
