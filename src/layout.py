"""Stage F: Fast two-way Render-Measure-Repair page-fit loop with B1.3 post-render integrity gate."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Literal, Tuple

from docx import Document
from docx.oxml.ns import qn

from src.doc_builder import (
    DEFAULT_TEMPLATE_PATH,
    build_plain_text_resume,
    extract_docx_plain_text,
    render_v2_docx,
    tighten_docx_spacing_within_floor,
)
from src.fact_bank import FactBankStore
from src.pdf_utils import (
    LibreOfficeNotFoundError,
    convert_docx_to_pdf_libreoffice,
    find_libreoffice_binary,
    inspect_and_render_pdf,
    inspect_docx_layout_constraints,
)
from src.planner import estimate_plan_lines, get_readd_candidates, score_facts_for_jd
from src.schemas import (
    CoverageMap,
    DraftResumeContent,
    JDProfile,
    PDFVerificationResult,
    PlannedBullet,
    ResumePlan,
    WrittenSentence,
)
from src.verifier import verify_rendered_text_integrity
from src.writer import select_fact_variant_text


def _sync_draft_to_plan_variants(
    draft: DraftResumeContent,
    plan: ResumePlan,
    store: FactBankStore,
) -> DraftResumeContent:
    """Sync DraftResumeContent cleanly whenever Stage F adjusts plan bullets or variants."""
    updated = copy.deepcopy(draft)

    ach_by_id = {
        b.source_fact_ids[0]: b
        for b in updated.achievements
        if b.source_fact_ids
    }
    new_ach = []
    for pb in plan.achievement_facts:
        if pb.fact_id in ach_by_id and pb.variant != "short":
            new_ach.append(ach_by_id[pb.fact_id])
        else:
            new_ach.append(select_fact_variant_text(pb, store, is_achievement=True))
    updated.achievements = new_ach

    for p_role, d_role in zip(plan.roles, updated.roles):
        d_sp_map = {sp.subproject_id: sp for sp in d_role.subprojects}
        for p_sp in p_role.subprojects:
            d_sp = d_sp_map.get(p_sp.subproject_id)
            if not d_sp:
                continue
            d_sp.title = p_sp.title
            by_fid = {
                b.source_fact_ids[0]: b
                for b in d_sp.bullets
                if b.source_fact_ids
            }
            rebuilt = []
            for pb in p_sp.bullets:
                fact = store.facts_by_id[pb.fact_id]
                if pb.fact_id in by_fid and pb.variant == "medium":
                    rebuilt.append(by_fid[pb.fact_id])
                elif pb.fact_id in by_fid and pb.variant == "long" and len(by_fid[pb.fact_id].text) >= len(fact.variants.long) - 10:
                    rebuilt.append(by_fid[pb.fact_id])
                else:
                    rebuilt.append(
                        WrittenSentence(text=getattr(fact.variants, pb.variant), source_fact_ids=[pb.fact_id])
                    )
            d_sp.bullets = rebuilt

    if plan.projects_mode == "omitted":
        updated.projects_compact_line = None
        updated.projects = []
    elif plan.projects_mode == "compact":
        updated.projects = []
        updated.projects_compact_line = WrittenSentence(
            text=(
                "Independent Python & AI Projects: Built GPT-assisted health analysis tool "
                "(Python, REST APIs, Supabase, MCP) and autonomous multi-agent workflow."
            ),
            source_fact_ids=["F-PROJ-HEALTH-001", "F-PROJ-HEALTH-002", "F-PROJ-HEALTH-003", "F-PROJ-YT-001"],
        )

    return updated


def _assert_render_integrity(
    rendered_text: str,
    draft: DraftResumeContent,
    store: FactBankStore,
    stage_label: str,
) -> None:
    issues = verify_rendered_text_integrity(rendered_text, draft, store)
    if issues:
        details = "; ".join(f"[{v.rule}] {v.message}" for v in issues)
        raise RuntimeError(f"Post-render integrity gate failed ({stage_label}): {details}")


def _can_readd_to_subproject(sp_id: str, cur_count: int, jd: JDProfile) -> bool:
    if not jd.is_ai_heavy:
        if sp_id == "340b_genie_agent" and cur_count >= 3:
            return False
        if sp_id == "pocos_decommission_automation" and cur_count >= 2:
            return False
    return True


def _readd_best_dropped_fact(
    plan: ResumePlan,
    candidates: list[tuple[str, str, str, float]],
    jd: JDProfile,
    variant: Literal["short", "medium", "long"] = "medium",
) -> str | None:
    present_ids = {
        pb.fact_id
        for r in plan.roles
        for sp in r.subprojects
        for pb in sp.bullets
    }
    for fid, role_id, target_sp_id, _ in candidates:
        if fid in present_ids:
            continue
        for role in plan.roles:
            if role.role_id != role_id:
                continue
            for sp in role.subprojects:
                if sp.subproject_id == target_sp_id:
                    if not _can_readd_to_subproject(target_sp_id, len(sp.bullets), jd):
                        break
                    sp.bullets.append(PlannedBullet(fact_id=fid, variant=variant))
                    return fid
    return None


def _apply_relaxed_line_spacing(docx_path: Path, line_twips: int = 276) -> None:
    """Slightly relax spacing when Page 2 still has spare vertical whitespace (strictly >= 1.0)."""
    doc = Document(str(docx_path))
    for para in doc.paragraphs:
        pPr = para._p.pPr
        if pPr is None:
            continue
        spacing = pPr.find(qn("w:spacing"))
        if spacing is not None:
            line_raw = spacing.get(qn("w:line"))
            if line_raw and line_raw.isdigit() and int(line_raw) < line_twips:
                spacing.set(qn("w:line"), str(line_twips))
    doc.save(str(docx_path))


def fit_and_render_resume(
    draft: DraftResumeContent,
    plan: ResumePlan,
    jd: JDProfile,
    coverage: CoverageMap,
    store: FactBankStore,
    *,
    page_size: Literal["Letter", "A4"] = "Letter",
    target_pages: int = 2,
    min_page2_fill_pct: float = 85.0,
    zoom: float = 2.0,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Tuple[DraftResumeContent, ResumePlan, PDFVerificationResult]:
    """Fast two-way Stage F loop: trim if >2 pages, refill Page 2 if <85% full, and verify integrity."""
    work_plan = copy.deepcopy(plan)
    work_draft = copy.deepcopy(draft)
    fact_scores = score_facts_for_jd(jd, coverage, store)
    layout_actions: list[str] = []

    try:
        soffice_bin = find_libreoffice_binary()
    except LibreOfficeNotFoundError as exc:
        with tempfile.TemporaryDirectory(prefix="ats_docx_only_") as tmp_dir:
            docx_path = Path(tmp_dir) / "tailored_resume.docx"
            render_v2_docx(
                work_draft, work_plan, store, docx_path,
                page_size=page_size, template_path=template_path,
            )
            docx_txt = extract_docx_plain_text(docx_path)
            _assert_render_integrity(docx_txt, work_draft, store, "DOCX")
            min_font, min_margin, min_line = inspect_docx_layout_constraints(docx_path)
            return (
                work_draft,
                work_plan,
                PDFVerificationResult(
                    pdf_bytes=b"",
                    docx_bytes=docx_path.read_bytes(),
                    plain_text=build_plain_text_resume(work_draft, work_plan, store),
                    page_count=0,
                    ats_text_selectable=False,
                    chars_per_page=[],
                    page_images_png=[],
                    page2_fill_pct=None,
                    link_urls=[],
                    min_font_pt=min_font,
                    min_margin_inches=min_margin,
                    min_line_spacing=min_line,
                    layout_actions=layout_actions,
                    adjustment_note=str(exc),
                ),
            )

    def _render_and_measure(
        d_cur: DraftResumeContent,
        p_cur: ResumePlan,
        spacing_step: int = 0,
        relaxed_line_twips: int | None = None,
    ) -> PDFVerificationResult:
        with tempfile.TemporaryDirectory(prefix="ats_fit_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            docx_path = tmp_path / "tailored_resume.docx"
            pdf_out_dir = tmp_path / "pdf_out"
            render_v2_docx(
                d_cur, p_cur, store, docx_path,
                page_size=page_size, template_path=template_path,
            )
            note = tighten_docx_spacing_within_floor(docx_path, spacing_step)
            if relaxed_line_twips is not None and spacing_step == 0:
                _apply_relaxed_line_spacing(docx_path, relaxed_line_twips)
            docx_txt = extract_docx_plain_text(docx_path)
            _assert_render_integrity(docx_txt, d_cur, store, "DOCX")

            pdf_path = convert_docx_to_pdf_libreoffice(docx_path, pdf_out_dir, soffice_bin=soffice_bin)
            pages, selectable, chars, imgs, pdf_txt, p2_fill, link_urls = inspect_and_render_pdf(
                pdf_path, zoom=zoom
            )
            _assert_render_integrity(pdf_txt, d_cur, store, "PDF")
            min_font, min_margin, min_line = inspect_docx_layout_constraints(docx_path)
            return PDFVerificationResult(
                pdf_bytes=pdf_path.read_bytes(),
                docx_bytes=docx_path.read_bytes(),
                plain_text=build_plain_text_resume(d_cur, p_cur, store),
                page_count=pages,
                ats_text_selectable=selectable,
                chars_per_page=chars,
                page_images_png=imgs,
                page2_fill_pct=p2_fill,
                link_urls=link_urls,
                min_font_pt=min_font,
                min_margin_inches=min_margin,
                min_line_spacing=min_line,
                layout_actions=list(layout_actions),
                adjustment_note=note,
            )

    result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    # 1. Shrink pass if > target_pages
    if result.page_count > target_pages:
        for role in work_plan.roles:
            for sp in role.subprojects:
                for pb in sp.bullets:
                    if fact_scores.get(pb.fact_id, 0.0) < 5.0 and pb.variant != "short":
                        pb.variant = "short"
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        layout_actions.append("Compressed lowest-weight bullet variants to short.")
        result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    while result.page_count > target_pages and work_plan.achievement_facts:
        dropped = work_plan.achievement_facts.pop()
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        layout_actions.append(f"Dropped achievement {dropped.fact_id} to fit 2 pages.")
        result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    while result.page_count > target_pages:
        candidates = []
        for role in work_plan.roles:
            for sp in role.subprojects:
                if len(sp.bullets) > 2:
                    for pb in sp.bullets:
                        candidates.append((fact_scores.get(pb.fact_id, 0.0), sp, pb))
        if not candidates:
            break
        candidates.sort(key=lambda x: x[0])
        _, sp_ref, pb_ref = candidates[0]
        sp_ref.bullets.remove(pb_ref)
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        layout_actions.append(f"Dropped lowest-weight bullet {pb_ref.fact_id} to fit 2 pages.")
        result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    if result.page_count > target_pages and work_plan.projects_mode != "omitted":
        work_plan.projects_mode = "omitted"
        work_plan.projects = []
        work_plan.section_order = [s for s in work_plan.section_order if s != "projects"]
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        layout_actions.append("Dropped Projects section to fit 2 pages.")
        result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    for step in (1, 2):
        if result.page_count <= target_pages:
            break
        layout_actions.append(f"Applied floor-safe padding/margin step {step}.")
        result = _render_and_measure(work_draft, work_plan, spacing_step=step)

    # 2. Fast batched Q1 two-way refill pass if Page 2 < min_page2_fill_pct
    def _needs_fill(res: PDFVerificationResult) -> bool:
        return res.page_count < target_pages or (
            res.page_count == target_pages and (res.page2_fill_pct or 0.0) < min_page2_fill_pct
        )

    if _needs_fill(result):
        readd_pool = get_readd_candidates(jd, coverage, work_plan, store)
        snap_plan = copy.deepcopy(work_plan)
        snap_draft = copy.deepcopy(work_draft)
        added_ids: list[str] = []
        for _ in range(len(readd_pool)):
            added = _readd_best_dropped_fact(work_plan, readd_pool, jd, variant="medium")
            if not added:
                break
            added_ids.append(added)

        if added_ids:
            work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
            trial = _render_and_measure(work_draft, work_plan, spacing_step=0)
            if trial.page_count <= target_pages:
                result = trial
                layout_actions.append(f"Re-added high-relevance facts {added_ids} to fill Page 2.")
            else:
                # Step back from batch one-by-one until <= 2 pages
                work_plan = snap_plan
                work_draft = snap_draft
                for fid_try in added_ids:
                    s_p = copy.deepcopy(work_plan)
                    s_d = copy.deepcopy(work_draft)
                    _readd_best_dropped_fact(work_plan, [c for c in readd_pool if c[0] == fid_try], jd, variant="medium")
                    work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
                    t_res = _render_and_measure(work_draft, work_plan, spacing_step=0)
                    if t_res.page_count <= target_pages:
                        result = t_res
                        layout_actions.append(f"Re-added fact {fid_try} to fill Page 2.")
                    else:
                        work_plan = s_p
                        work_draft = s_d
                        break

    # 3. Fast batched variant expansion (medium -> long) if Page 2 still < 85%
    if _needs_fill(result):
        snap_plan = copy.deepcopy(work_plan)
        snap_draft = copy.deepcopy(work_draft)
        upgraded_any = False
        for role in work_plan.roles:
            for sp in role.subprojects:
                for pb in sp.bullets:
                    if pb.variant in ("short", "medium"):
                        pb.variant = "long"
                        upgraded_any = True
        if upgraded_any:
            work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
            trial = _render_and_measure(work_draft, work_plan, spacing_step=0)
            if trial.page_count <= target_pages:
                result = trial
                layout_actions.append("Expanded bullet variants to long for fuller Page 2.")
            else:
                # Restore and upgrade only top half by score
                work_plan = snap_plan
                work_draft = snap_draft
                scored_pbs = sorted(
                    [
                        (fact_scores.get(pb.fact_id, 0.0), pb)
                        for role in work_plan.roles
                        for sp in role.subprojects
                        for pb in sp.bullets
                        if pb.variant in ("short", "medium")
                    ],
                    key=lambda x: x[0],
                    reverse=True,
                )
                for _, pb in scored_pbs[: max(1, len(scored_pbs) // 2)]:
                    pb.variant = "long"
                work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
                trial2 = _render_and_measure(work_draft, work_plan, spacing_step=0)
                if trial2.page_count <= target_pages:
                    result = trial2
                    layout_actions.append("Expanded top-scoring bullets to long for Page 2 fill.")
                else:
                    work_plan = snap_plan
                    work_draft = snap_draft

    # 4. If Page 2 is still < 85% full, gently restore full 4-line certifications / compact Projects / 1.15x spacing
    if _needs_fill(result) and len(work_plan.certifications_list) < 4:
        snap_plan = copy.deepcopy(work_plan)
        work_plan.certifications_list = [
            "Microsoft Certified: Azure Data Engineer Associate (DP-203)",
            "Microsoft Certified: Azure AI Engineer Associate (AI-102)",
            "Microsoft Certified: Power BI Data Analyst (PL-300)",
            "Agentic AI Certification — IIT Madras (Ongoing)",
        ]
        trial = _render_and_measure(work_draft, work_plan, spacing_step=0)
        if trial.page_count <= target_pages:
            result = trial
            layout_actions.append("Expanded ordered Certifications to 4 lines for Page 2 fill.")
        else:
            work_plan = snap_plan

    if _needs_fill(result) and work_plan.projects_mode == "omitted":
        snap_plan = copy.deepcopy(work_plan)
        snap_draft = copy.deepcopy(work_draft)
        work_plan.projects_mode = "compact"
        if "projects" not in work_plan.section_order:
            edu_idx = work_plan.section_order.index("education") if "education" in work_plan.section_order else len(work_plan.section_order)
            work_plan.section_order.insert(edu_idx, "projects")
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        trial = _render_and_measure(work_draft, work_plan, spacing_step=0)
        if trial.page_count <= target_pages:
            result = trial
            layout_actions.append("Added 1 compact Projects line to fill Page 2.")
        else:
            work_plan = snap_plan
            work_draft = snap_draft

    if _needs_fill(result):
        trial = _render_and_measure(work_draft, work_plan, spacing_step=0, relaxed_line_twips=276)
        if trial.page_count <= target_pages:
            result = trial
            layout_actions.append("Set comfortable 1.15x line spacing to fill Page 2 >=85%.")

    work_plan.estimated_lines = estimate_plan_lines(work_plan, store)
    result.layout_actions = layout_actions
    return work_draft, work_plan, result
