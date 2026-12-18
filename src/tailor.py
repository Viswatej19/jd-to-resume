"""V2 end-to-end orchestrator running Stages A through G and Application Assist."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

from openai import OpenAI

from src.doc_builder import DEFAULT_TEMPLATE_PATH, build_output_filenames
from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd, clean_job_description
from src.layout import fit_and_render_resume
from src.llm_client import estimate_api_cost
from src.mapper import map_jd_to_evidence
from src.planner import plan_resume
from src.schemas import (
    DiffEntry,
    DraftResumeContent,
    LLMStageLog,
    TailoringRunResult,
    TokenUsageInfo,
)
from src.scoring import (
    build_match_report,
    export_report_json,
    export_report_markdown,
    generate_application_assist,
)
from src.verifier import strip_markdown_bold
from src.writer import write_and_verify_resume


def build_traceable_diffs(
    draft: DraftResumeContent, store: FactBankStore
) -> List[DiffEntry]:
    """Build per-sentence audit diffs linking tailored lines directly to master fact texts."""
    diffs: List[DiffEntry] = []

    def _raw_joined(fids: List[str]) -> str:
        return " | ".join(
            f"[{fid}] {store.facts_by_id[fid].raw}"
            for fid in fids
            if fid in store.facts_by_id
        )

    for idx, sent in enumerate(draft.summary_sentences):
        diffs.append(
            DiffEntry(
                section="Professional Summary",
                slot_label=f"Sentence #{idx + 1}",
                source_fact_ids=sent.source_fact_ids,
                original_facts_text=_raw_joined(sent.source_fact_ids),
                tailored_text=strip_markdown_bold(sent.text),
            )
        )

    for idx, sent in enumerate(draft.achievements):
        diffs.append(
            DiffEntry(
                section="Key Achievements",
                slot_label=f"Achievement #{idx + 1}",
                source_fact_ids=sent.source_fact_ids,
                original_facts_text=_raw_joined(sent.source_fact_ids),
                tailored_text=strip_markdown_bold(sent.text),
            )
        )

    sp_titles = {
        sp["subproject_id"]: f"{r['title']} | {sp['title']}"
        for r in store.static_profile["experience_roles"]
        for sp in r["subprojects"]
    }
    for role in draft.roles:
        for sp in role.subprojects:
            sec = sp_titles.get(sp.subproject_id, sp.subproject_id)
            for idx, b in enumerate(sp.bullets):
                diffs.append(
                    DiffEntry(
                        section=sec,
                        slot_label=f"Bullet #{idx + 1}",
                        source_fact_ids=b.source_fact_ids,
                        original_facts_text=_raw_joined(b.source_fact_ids),
                        tailored_text=strip_markdown_bold(b.text),
                    )
                )

    if draft.projects_compact_line is not None:
        diffs.append(
            DiffEntry(
                section="Projects (Compact)",
                slot_label="Compact Line",
                source_fact_ids=draft.projects_compact_line.source_fact_ids,
                original_facts_text=_raw_joined(draft.projects_compact_line.source_fact_ids),
                tailored_text=strip_markdown_bold(draft.projects_compact_line.text),
            )
        )

    proj_titles = {p["project_id"]: p["title"] for p in store.static_profile["projects"]}
    for proj in draft.projects:
        sec = proj_titles.get(proj.project_id, proj.project_id)
        for idx, b in enumerate(proj.bullets):
            diffs.append(
                DiffEntry(
                    section=sec,
                    slot_label=f"Bullet #{idx + 1}",
                    source_fact_ids=b.source_fact_ids,
                    original_facts_text=_raw_joined(b.source_fact_ids),
                    tailored_text=strip_markdown_bold(b.text),
                )
            )

    return diffs


def run_v2_pipeline(
    job_description: str,
    *,
    store: Optional[FactBankStore] = None,
    api_key: Optional[str] = None,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    use_responses_api: Optional[bool] = None,
    company_name: str = "",
    target_role: str = "",
    page_size: Literal["Letter", "A4"] = "Letter",
    allow_missing_links: bool = False,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    cache_dir: Optional[Path] = None,
    client: Optional[OpenAI] = None,
) -> TailoringRunResult:
    """Execute the full V2 multi-stage pipeline (Stages A-G)."""
    fb_store = store or FactBankStore.load()
    if not allow_missing_links:
        ok, missing = fb_store.has_valid_profile_links()
        if not ok:
            raise ValueError(
                f"Missing full profile URL(s) in static_profile.json: {', '.join(missing)}. "
                "Add your LinkedIn / GitHub profile handles before generating."
            )

    cleaned_jd = clean_job_description(job_description)
    if len(cleaned_jd) < 40:
        raise ValueError("Please paste a complete Job Description (at least 40 characters).")

    t0 = time.perf_counter()
    stage_logs: List[LLMStageLog] = []

    # Stage A: JD Analyzer
    jd_profile, log_a = analyze_jd(
        cleaned_jd,
        fb_store,
        api_key=api_key,
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        cache_dir=cache_dir,
        client=client,
    )
    if log_a:
        stage_logs.append(log_a)

    # Stage B: Deterministic Evidence Mapper
    coverage = map_jd_to_evidence(jd_profile, fb_store)

    # Stage C: Line-Budgeted Selector / Planner
    plan, log_c = plan_resume(
        jd_profile,
        coverage,
        fb_store,
        api_key=api_key,
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        client=client,
    )
    if log_c:
        stage_logs.append(log_c)

    # Stage D + Stage E: Writer + Verifier + Repair loop
    draft, verification_report, logs_de = write_and_verify_resume(
        jd_profile,
        coverage,
        plan,
        fb_store,
        api_key=api_key,
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        client=client,
    )
    stage_logs.extend(logs_de)

    # Stage F: Render-Measure-Repair Page Fit
    fitted_draft, fitted_plan, pdf_result = fit_and_render_resume(
        draft,
        plan,
        jd_profile,
        coverage,
        fb_store,
        page_size=page_size,
        target_pages=2,
        template_path=template_path,
    )

    # Stage G: Deterministic Match Report & Application Assist
    match_report = build_match_report(jd_profile, coverage, fitted_draft, fb_store)
    assist_outputs, log_assist = generate_application_assist(
        jd_profile,
        match_report,
        fb_store,
        api_key=api_key,
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        client=client,
    )
    if log_assist:
        stage_logs.append(log_assist)

    # Usage & Cost aggregation
    total_prompt = sum(lg.prompt_tokens for lg in stage_logs)
    total_comp = sum(lg.completion_tokens for lg in stage_logs)
    total_toks = sum(lg.total_tokens for lg in stage_logs)
    cost_usd, is_fallback = estimate_api_cost(model, total_prompt, total_comp)
    usage = TokenUsageInfo(
        model=model,
        prompt_tokens=total_prompt,
        completion_tokens=total_comp,
        total_tokens=total_toks,
        estimated_cost_usd=cost_usd,
        pricing_is_fallback=is_fallback,
        latency_seconds=round(time.perf_counter() - t0, 2),
        stage_logs=stage_logs,
    )

    resolved_company = company_name.strip() or jd_profile.company
    resolved_role = target_role.strip() or jd_profile.role_title
    pdf_fn, docx_fn, txt_fn = build_output_filenames(fb_store, resolved_company, resolved_role)

    return TailoringRunResult(
        jd_profile=jd_profile,
        coverage_map=coverage,
        plan=fitted_plan,
        draft=fitted_draft,
        verification_report=verification_report,
        match_report=match_report,
        assist_outputs=assist_outputs,
        usage=usage,
        diffs=build_traceable_diffs(fitted_draft, fb_store),
        pdf_result=pdf_result,
        pdf_filename=pdf_fn,
        docx_filename=docx_fn,
        txt_filename=txt_fn,
        report_json_str=export_report_json(jd_profile, coverage, match_report),
        report_md_str=export_report_markdown(jd_profile, coverage, match_report),
    )
