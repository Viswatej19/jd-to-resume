"""Stage G & Sections 8-9: Deterministic Match Report, Keyword Audit, Interview Prep & Application Assist."""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from openai import OpenAI

from src.fact_bank import FactBankStore, _alias_pattern
from src.llm_client import call_structured_openai
from src.schemas import (
    ApplicationAssistOutputs,
    CoverageMap,
    DraftResumeContent,
    GapActionItem,
    InterviewPrepItem,
    JDProfile,
    KeywordHit,
    LLMStageLog,
    MatchReport,
    ScreeningQA,
)
from src.verifier import strip_markdown_bold


def draft_to_section_texts(draft: DraftResumeContent, store: FactBankStore) -> Dict[str, str]:
    """Flatten DraftResumeContent into per-section plain text for keyword counting."""
    sections: Dict[str, str] = {
        "Header": draft.headline,
        "Summary": " ".join(strip_markdown_bold(s.text) for s in draft.summary_sentences),
        "Key Achievements": " ".join(strip_markdown_bold(b.text) for b in draft.achievements),
        "Skills": " ".join(
            f"{r.category_label}: {', '.join(r.skills)}" for r in draft.skill_rows
        ),
    }

    exp_parts: List[str] = []
    for role in draft.roles:
        for sp in role.subprojects:
            if sp.title:
                exp_parts.append(sp.title)
            exp_parts.extend(strip_markdown_bold(b.text) for b in sp.bullets)
    sections["Experience"] = " ".join(exp_parts)

    proj_parts: List[str] = []
    if draft.projects_compact_line is not None:
        proj_parts.append(strip_markdown_bold(draft.projects_compact_line.text))
    for p in draft.projects:
        proj_parts.extend(strip_markdown_bold(b.text) for b in p.bullets)
    if proj_parts:
        sections["Projects"] = " ".join(proj_parts)

    sections["Certifications"] = " ".join(store.static_profile.get("certifications", []))
    return sections


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(phrase.strip())}(?![A-Za-z0-9_])", re.IGNORECASE)


def _requirement_reflected_in_text(
    canonical_skills: List[str],
    req_text: str,
    resume_text: str,
    store: FactBankStore,
) -> bool:
    for sk in canonical_skills:
        ont = store.ontology_by_canonical.get(sk)
        candidates = [sk, *(ont.aliases if ont else [])]
        if any(_alias_pattern(c).search(resume_text) for c in candidates):
            return True

    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9/+_-]{4,}", req_text.lower())
        if tok not in {
            "experience", "strong", "ability", "good", "understanding", "with", "using",
            "such", "skills", "concept", "concepts", "patterns", "similar", "role", "development",
        }
    ]
    if not tokens:
        return False
    hits = sum(1 for t in tokens if _phrase_pattern(t).search(resume_text))
    return hits >= max(1, min(2, len(tokens)))


def _build_years_gap_note(jd: JDProfile, store: FactBankStore) -> Optional[str]:
    actual_years = store.computed_experience_years()
    if jd.min_years is None or jd.min_years <= actual_years:
        return None
    years_disp = store.static_profile.get("experience_years_display", "4.5 years")
    return (
        f"With {years_disp} of focused production data engineering experience at Optum (UnitedHealth Group), "
        f"I bring hands-on ownership matching senior-level scope—including a Jan 2026 promotion to Senior Data Engineering Analyst, "
        f"70% faster 340B processing, and SQL/Spark optimization across 100M+ record enterprise datasets. "
        f"Having led end-to-end Azure Databricks, ADF, ADLS, and Teradata migration releases alongside onshore governance and QA teams, "
        f"I can step directly into production delivery for this {jd.role_title} role."
    )


def _is_bridge_phrase(phrase: str, store: FactBankStore) -> bool:
    p_low = phrase.strip().lower()
    for s in store.ontology:
        if s.status == "bridge_only":
            if any(c.lower() == p_low or p_low in c.lower() for c in [s.canonical, *s.aliases]):
                return True
    return False


def _build_interview_prep(
    draft: DraftResumeContent, store: FactBankStore
) -> List[InterviewPrepItem]:
    items: List[InterviewPrepItem] = []

    exp_text_combined = " ".join(
        strip_markdown_bold(b.text)
        for r in draft.roles
        for sp in r.subprojects
        for b in sp.bullets
    )

    all_bullets = list(draft.achievements)
    for role in draft.roles:
        for sp in role.subprojects:
            all_bullets.extend(sp.bullets)
    for proj in draft.projects:
        all_bullets.extend(proj.bullets)

    for b in all_bullets:
        plain = strip_markdown_bold(b.text)
        facts = [store.facts_by_id[fid] for fid in b.source_fact_ids if fid in store.facts_by_id]
        raw_ctx = " ".join(f.raw for f in facts)

        risk_note = None
        if "$5M" in plain and "$5M" not in exp_text_combined:
            risk_note = "Interview risk, needs a backing story: $5M appears only in Key Achievements without an Experience bullet detailing how it was measured."
        elif "$5M" in plain:
            risk_note = "Verify exact cost-savings breakdown (compute, storage, decommissioned licenses) before the interview."
        elif "70%" in plain:
            risk_note = "Be ready to explain exact before/after runtime baseline comparing Python containers vs Databricks Workflows."
        elif "150+" in plain:
            risk_note = "Be ready to describe how Genie SQL grounding and DAU adoption were measured."

        likely_q = f"Walk me through how you executed: \"{plain[:95]}{'...' if len(plain) > 95 else ''}\""
        if "unity catalog" in plain.lower() or "metadata" in plain.lower():
            likely_q = "How did you govern metadata, table schemas, and access controls in Unity Catalog?"
        elif "partition" in plain.lower() or "optimization" in plain.lower() or "100m+" in plain.lower():
            likely_q = "What specific bottlenecks did you diagnose and how did you tune Spark/SQL performance?"
        elif "observable" in plain.lower() or "troubleshooting" in plain.lower() or "monitoring" in plain.lower():
            likely_q = "How did you structure pipeline observability, monitoring, and debugging?"
        elif "migration" in plain.lower() or "teradata" in plain.lower():
            likely_q = "How did you validate data completeness, consistency, and cutover safety during the Teradata migration?"

        star = (
            f"S/T: Context grounded in {b.source_fact_ids} at Optum ({raw_ctx}).\n"
            f"A: Implemented directly using the exact tools/patterns recorded in {', '.join(b.source_fact_ids)}.\n"
            f"R: Delivered the verified impact stated in the bullet without overclaiming scope."
        )
        items.append(
            InterviewPrepItem(
                bullet_text=plain,
                source_fact_ids=b.source_fact_ids,
                likely_question=likely_q,
                star_answer_skeleton=star,
                risk_note=risk_note,
            )
        )

    if "Snowflake" in store.unevidenced_skill_names():
        items.append(
            InterviewPrepItem(
                bullet_text="[Risk Check] Snowflake (excluded from Skills until evidenced)",
                source_fact_ids=[],
                likely_question="You mentioned Snowflake previously—what production workloads did you run on Snowflake?",
                star_answer_skeleton=(
                    "S/T: Currently excluded from tailored resume because no verified bullet exists in fact_bank.json.\n"
                    "A: Add a concrete Snowflake project/task via Evidence Intake before claiming it.\n"
                    "R: Prevents interview mismatch."
                ),
                risk_note="Interview risk, needs a backing story: excluded until confirmed via Evidence Intake.",
            )
        )
    return items


def build_match_report(
    jd: JDProfile,
    coverage: CoverageMap,
    draft: DraftResumeContent,
    store: FactBankStore,
) -> MatchReport:
    """Stage G: Compute deterministic coverage, keyword audit (present/bridged/honest gap), and prep."""
    sec_texts = draft_to_section_texts(draft, store)
    full_resume_text = "\n".join(sec_texts.values())

    top_exp_bullets: List[str] = []
    for role in draft.roles:
        for sp in role.subprojects:
            for b in sp.bullets:
                if len(top_exp_bullets) < 8:
                    top_exp_bullets.append(strip_markdown_bold(b.text))
    first_screen_text = " ".join(
        [
            sec_texts.get("Header", ""),
            sec_texts.get("Summary", ""),
            sec_texts.get("Key Achievements", ""),
            sec_texts.get("Skills", ""),
            *top_exp_bullets,
        ]
    )

    must_items = [c for c in coverage.items if c.is_must_have]
    nice_items = [c for c in coverage.items if not c.is_must_have]

    def _coverage_ratio(items) -> float:
        total_w = sum(i.weight for i in items)
        if total_w == 0:
            return 1.0
        hit_w = 0.0
        for i in items:
            if i.strength in ("strong", "bridge") and _requirement_reflected_in_text(
                i.canonical_skills, i.requirement_text, full_resume_text, store
            ):
                if i.missing_skills and i.canonical_skills:
                    evidenced_ratio = max(
                        0.0,
                        (len(i.canonical_skills) - len(i.missing_skills)) / len(i.canonical_skills),
                    )
                    hit_w += i.weight * evidenced_ratio
                else:
                    hit_w += i.weight
        return round(hit_w / total_w, 3)

    must_cov = _coverage_ratio(must_items)
    nice_cov = _coverage_ratio(nice_items)

    if must_items:
        top_w = sum(
            i.weight
            for i in must_items
            if i.strength in ("strong", "bridge")
            and _requirement_reflected_in_text(i.canonical_skills, i.requirement_text, first_screen_text, store)
        )
        first_screen = round(top_w / sum(i.weight for i in must_items), 3)
    else:
        first_screen = 1.0

    keyword_hits: List[KeywordHit] = []
    for phrase in jd.ats_phrases:
        pat = _phrase_pattern(phrase)
        total_cnt = 0
        hit_sections: List[str] = []
        for sec_name, sec_txt in sec_texts.items():
            cnt = len(pat.findall(sec_txt))
            if cnt > 0:
                total_cnt += cnt
                hit_sections.append(sec_name)
        if total_cnt == 0:
            status = "honest gap"
        elif _is_bridge_phrase(phrase, store):
            status = "bridged"
        else:
            status = "present"
        keyword_hits.append(
            KeywordHit(phrase=phrase, count=total_cnt, sections=hit_sections, status=status)
        )

    low_hit_top = [kh.phrase for kh in keyword_hits[:10] if kh.count <= 1][:5]

    intake_lookup = {q.requirement_text: q for q in coverage.intake_questions}
    gap_list: List[GapActionItem] = []
    logged_gaps = set()

    for item in coverage.items:
        if item.strength == "none":
            logged_gaps.add(item.requirement_text.lower())
            if item.requirement_text in intake_lookup:
                gap_list.append(
                    GapActionItem(
                        requirement_text=item.requirement_text,
                        action_type="evidence_intake",
                        guidance=intake_lookup[item.requirement_text].question,
                    )
                )
            else:
                gap_list.append(
                    GapActionItem(
                        requirement_text=item.requirement_text,
                        action_type="interview_prep",
                        guidance="Not evidenced in fact bank; excluded from resume—prepare conceptual explanation.",
                    )
                )
        for ms in item.missing_skills:
            if ms.lower() not in logged_gaps:
                logged_gaps.add(ms.lower())
                action = (
                    "evidence_intake"
                    if ms in ("Spark Structured Streaming", "REST APIs", "Production Support", "Operational Resiliency", "Encryption / Masking / RBAC", "On-call / Incident SLAs")
                    else "interview_prep"
                )
                guidance = (
                    "Excluded from resume unless confirmed via Evidence Intake."
                    if action == "evidence_intake"
                    else f"Not evidenced in candidate fact bank; excluded from resume—prepare conceptual understanding of {ms}."
                )
                gap_list.append(
                    GapActionItem(
                        requirement_text=ms,
                        action_type=action,
                        guidance=guidance,
                    )
                )

    # Q3: Flag $5M headline-only metric as interview risk if unbacked in Experience
    exp_plain = sec_texts.get("Experience", "")
    ach_plain = sec_texts.get("Key Achievements", "")
    if "$5M" in ach_plain and "$5M" not in exp_plain:
        gap_list.append(
            GapActionItem(
                requirement_text="$5M Cost Savings (headline-only metric)",
                action_type="interview_prep",
                guidance="Interview risk, needs a backing story: add an Experience fact via Evidence Intake detailing which workloads were tuned and how $5M was measured.",
            )
        )

    years_note = _build_years_gap_note(jd, store)
    if years_note:
        gap_list.insert(
            0,
            GapActionItem(
                requirement_text=f"Experience threshold ({jd.min_years:g}+ years vs {store.static_profile.get('experience_years_display', '4.5 years')})",
                action_type="cover_note",
                guidance=years_note,
            ),
        )

    evidenced_map = store.evidenced_skills_with_facts()
    skill_evidence_map = {
        sk: evidenced_map.get(sk, [])
        for row in draft.skill_rows
        for sk in row.skills
    }

    bridge_log = list(
        dict.fromkeys(
            note
            for item in coverage.items
            if item.strength == "bridge"
            for note in item.bridge_notes
        )
    )

    interview_prep = _build_interview_prep(draft, store)

    return MatchReport(
        must_have_coverage=must_cov,
        nice_to_have_coverage=nice_cov,
        first_screen_score=first_screen,
        keyword_hits=keyword_hits,
        low_hit_top_phrases=low_hit_top,
        gap_list=gap_list,
        years_gap_note=years_note,
        skill_evidence_map=skill_evidence_map,
        bridge_log=bridge_log,
        interview_prep=interview_prep,
    )


def build_application_assist_deterministic(
    jd: JDProfile,
    match_report: MatchReport,
    store: FactBankStore,
) -> ApplicationAssistOutputs:
    """Build tailored outreach note, cover note, talking points, and 10 screening Q&As strictly from fact bank."""
    years_disp = store.static_profile.get("experience_years_display", "4.5 years")
    cover_note = match_report.years_gap_note or (
        f"With {years_disp} of production data engineering experience at Optum (UnitedHealth Group), "
        f"I build Azure Databricks, PySpark, ADF, ADLS, and Delta Lake medallion pipelines at enterprise scale. "
        f"Promoted to Senior Data Engineering Analyst (Jan 2026), I have delivered 70% faster 340B processing, "
        f"$5M in workload cost savings, and SQL tuning on 100M+ record datasets in close partnership with governance and business teams."
    )

    recruiter_msg = (
        f"Hi — I'm Viswatej Bhamidipati, a Senior Data Engineering Analyst at Optum (UnitedHealth Group) with {years_disp} "
        f"building Azure Databricks, PySpark, SQL, ADF, and ADLS lakehouse pipelines. "
        f"I noticed {jd.company}'s {jd.role_title} opening aligns closely with my hands-on work in Bronze-Silver-Gold Delta Lake "
        f"medallion engineering, Unity Catalog metadata governance, data quality controls, and legacy Teradata/Oracle migrations "
        f"(70% faster 340B processing, $5M cost savings, 100M+ record SQL optimization). "
        f"I'd welcome the chance to discuss how I can contribute to your production data engineering team."
    )

    talking_points = [
        f"Role alignment for {jd.company} ({jd.role_title}): Production Azure Databricks, PySpark, ADF, and ADLS pipeline delivery.",
        f"Domain & governance rigor ({jd.domain}): Unity Catalog metadata management, offshore data-access compliance mapping, and embedded Silver/Gold data quality controls.",
        "Measurable engineering impact: 70% faster 340B processing by migrating legacy containers to Databricks Workflows, plus $5M enterprise cost savings.",
        "Legacy modernization track record: Led Teradata-to-Databricks UDW migration and on-prem Oracle ADF ingestion with cross-platform validation.",
        "Cross-functional execution: Coordinated Global Report production deployments across onshore technology, QA, governance, and business partners.",
    ]

    screening_qas = [
        ScreeningQA(
            question="Tell me about your hands-on Databricks and PySpark experience.",
            answer="Built Bronze-Silver-Gold medallion architecture pipelines on Delta Lake using PySpark and Spark SQL, replacing legacy Python containers with Databricks Workflows for 70% faster 340B processing.",
            source_fact_ids=["F-340B-002", "F-340B-004"],
        ),
        ScreeningQA(
            question="How do you orchestrate and ingest data in Azure?",
            answer="Built trigger-based Azure Data Factory (ADF) pipeline orchestration ingesting on-prem Oracle into ADLS and multi-cloud sync pipelines into ADLS Gen2, paired with Databricks Workflows.",
            source_fact_ids=["F-340B-001", "F-340B-002", "F-GENIE-001"],
        ),
        ScreeningQA(
            question="How do you handle data modelling and incremental loads?",
            answer="Modelled Gold-layer fact and dimension tables with Slowly Changing Dimensions (SCD) history tracking and incremental Delta MERGE (upsert) loads.",
            source_fact_ids=["F-340B-005"],
        ),
        ScreeningQA(
            question="How do you ensure data quality and validation?",
            answer="Embedded automated data quality controls inside Silver/Gold transformations and validated consistency, completeness, and integrity during the Teradata-to-Databricks UDW migration.",
            source_fact_ids=["F-340B-006", "F-POCOS-007"],
        ),
        ScreeningQA(
            question="How do you approach monitoring and troubleshooting?",
            answer="Designed a modular, observable pipeline enabling clear pipeline monitoring and faster troubleshooting, while resolving user migration blockers during Databricks rollout.",
            source_fact_ids=["F-340B-003", "F-POCOS-008"],
        ),
        ScreeningQA(
            question="What is your experience with metadata management and data governance?",
            answer="Governed Gold-layer tables in Unity Catalog, managed Databricks access provisioning, mapped offshore data-access compliance, and defined MPWR/Global App ID naming standards.",
            source_fact_ids=["F-GENIE-002", "F-POCOS-008", "F-POCOS-009", "F-DECOM-004"],
        ),
        ScreeningQA(
            question="How have you tuned performance on large datasets?",
            answer="Executed performance tuning via table partitioning in transformations, SQL optimization on 100M+ record healthcare datasets, and workload tuning driving $5M in cost savings.",
            source_fact_ids=["F-340B-006", "F-POCOS-006", "F-CAREER-001"],
        ),
        ScreeningQA(
            question="Describe your CI/CD and engineering practices.",
            answer="Automated deployment of ADF and Databricks assets using GitHub repositories and GitHub Actions CI/CD, and mentored junior engineers via code reviews and KT sessions.",
            source_fact_ids=["F-GENIE-004", "F-GENIE-005"],
        ),
        ScreeningQA(
            question="How do you address the 5+ years requirement with ~4.5 years of experience?",
            answer="Despite 4.5 total years since July 2022, I earned a Jan 2026 promotion to Senior Data Engineering Analyst and led end-to-end production migrations, 100M+ record tuning, and $5M optimization initiatives.",
            source_fact_ids=["F-CAREER-001", "F-CAREER-002", "F-POCOS-006", "F-POCOS-007"],
        ),
        ScreeningQA(
            question="Do you have production experience with Kafka, Autosys, Netezza, or Informatica?",
            answer="No—my production migration and ingestion work has used Azure Data Factory, Databricks Workflows, on-prem Oracle, and Teradata rather than Kafka, Autosys, Netezza, or Informatica.",
            source_fact_ids=["F-340B-001", "F-340B-002", "F-POCOS-007"],
        ),
    ]

    return ApplicationAssistOutputs(
        recruiter_message=recruiter_msg,
        cover_note=cover_note,
        talking_points=talking_points,
        screening_qas=screening_qas,
    )


def generate_application_assist(
    jd: JDProfile,
    match_report: MatchReport,
    store: FactBankStore,
    *,
    api_key: Optional[str] = None,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    use_responses_api: Optional[bool] = None,
    client: Optional[OpenAI] = None,
) -> tuple[ApplicationAssistOutputs, Optional[LLMStageLog]]:
    """Generate tailored outreach, cover note, talking points, and 10 screening Q&As."""
    if not api_key and client is None:
        return build_application_assist_deterministic(jd, match_report, store), None

    facts_compact = [{"id": f.id, "raw": f.raw} for f in store.facts]
    sys_prompt = (
        "Generate honest application-assist materials grounded ONLY in the candidate's facts. "
        "Requirements: (1) recruiter_message <=120 words, (2) cover_note 3-4 sentences addressing any years gap "
        "confidently while stating real 4.5 years, (3) 5 talking_points grounded strictly in the JD text, "
        "(4) 10 screening_qas with source_fact_ids. Never invent skills not in the fact bank."
    )
    usr_prompt = (
        f"JD PROFILE:\n{jd.model_dump_json()}\n\n"
        f"YEARS GAP NOTE:\n{match_report.years_gap_note or 'None'}\n\n"
        f"GAPS:\n{[g.requirement_text for g in match_report.gap_list]}\n\n"
        f"FACTS:\n{json.dumps(facts_compact, ensure_ascii=False)}"
    )
    outputs, log = call_structured_openai(
        stage="stage_g_application_assist",
        response_model=ApplicationAssistOutputs,
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
        api_key=api_key or "",
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        temperature=0.2,
        client=client,
    )
    return outputs, log


def export_report_json(jd: JDProfile, coverage: CoverageMap, match_report: MatchReport) -> str:
    payload = {
        "jd_profile": jd.model_dump(),
        "coverage_map": coverage.model_dump(),
        "match_report": match_report.model_dump(),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def export_report_markdown(jd: JDProfile, coverage: CoverageMap, match_report: MatchReport) -> str:
    lines = [
        f"# Match & Gap Report: {jd.company} — {jd.role_title}",
        "",
        f"- **Must-Have Coverage:** {match_report.must_have_coverage * 100:.1f}%",
        f"- **Nice-to-Have Coverage:** {match_report.nice_to_have_coverage * 100:.1f}%",
        f"- **First-Screen Visibility Score:** {match_report.first_screen_score * 100:.1f}%",
        "",
        "## Keyword Audit",
        "| Phrase | Count | Sections | Status |",
        "|---|---:|---|---|",
    ]
    for kh in match_report.keyword_hits:
        secs = ", ".join(kh.sections) if kh.sections else "—"
        lines.append(f"| {kh.phrase} | {kh.count} | {secs} | {kh.status} |")

    lines.extend(["", "## Honest Gaps & Actions"])
    for g in match_report.gap_list:
        lines.append(f"- **[{g.action_type}]** {g.requirement_text}: {g.guidance}")

    if match_report.bridge_log:
        lines.extend(["", "## Allowed Honest Bridges Used"])
        for b in match_report.bridge_log:
            lines.append(f"- {b}")

    return "\n".join(lines) + "\n"
