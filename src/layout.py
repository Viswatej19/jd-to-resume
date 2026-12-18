"""Stage F: Render-measure-repair page-fit loop respecting hard layout floors."""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Literal, Optional, Tuple

from src.doc_builder import (
    DEFAULT_TEMPLATE_PATH,
    build_plain_text_resume,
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
from src.planner import score_facts_for_jd
from src.schemas import (
    CoverageMap,
    DraftResumeContent,
    JDProfile,
    PDFVerificationResult,
    ResumePlan,
    WrittenSentence,
)


def _sync_draft_to_plan_variants(
    draft: DraftResumeContent,
    plan: ResumePlan,
    store: FactBankStore,
) -> DraftResumeContent:
    """When compressing plan bullets for page fit, sync affected bullets cleanly from fact_bank variants."""
    updated = copy.deepcopy(draft)

    # Sync achievements
    keep_ach_ids = {b.fact_id for b in plan.achievement_facts}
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
            fact = store.facts_by_id[pb.fact_id]
            new_ach.append(
                WrittenSentence(text=getattr(fact.variants, pb.variant), source_fact_ids=[pb.fact_id])
            )
    updated.achievements = new_ach

    # Sync role bullets
    for p_role, d_role in zip(plan.roles, updated.roles):
        d_sp_map = {sp.subproject_id: sp for sp in d_role.subprojects}
        for p_sp in p_role.subprojects:
            d_sp = d_sp_map.get(p_sp.subproject_id)
            if not d_sp:
                continue
            by_fid = {
                b.source_fact_ids[0]: b
                for b in d_sp.bullets
                if b.source_fact_ids
            }
            rebuilt = []
            for pb in p_sp.bullets:
                if pb.variant == "short":
                    fact = store.facts_by_id[pb.fact_id]
                    rebuilt.append(
                        WrittenSentence(text=fact.variants.short, source_fact_ids=[pb.fact_id])
                    )
                elif pb.fact_id in by_fid:
                    rebuilt.append(by_fid[pb.fact_id])
            d_sp.bullets = rebuilt

    if plan.projects_mode == "omitted":
        updated.projects_compact_line = None
        updated.projects = []
    elif plan.projects_mode == "compact":
        updated.projects = []
        if updated.projects_compact_line is None:
            updated.projects_compact_line = WrittenSentence(
                text="Independent AI/Python Projects: Built GPT-assisted health analysis tool (REST APIs, Supabase, MCP) and autonomous multi-agent workflow.",
                source_fact_ids=["F-PROJ-HEALTH-001", "F-PROJ-HEALTH-002", "F-PROJ-HEALTH-003", "F-PROJ-YT-001"],
            )

    return updated


def fit_and_render_resume(
    draft: DraftResumeContent,
    plan: ResumePlan,
    jd: JDProfile,
    coverage: CoverageMap,
    store: FactBankStore,
    *,
    page_size: Literal["Letter", "A4"] = "Letter",
    target_pages: int = 2,
    zoom: float = 2.0,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Tuple[DraftResumeContent, ResumePlan, PDFVerificationResult]:
    """Render DOCX, convert via LibreOffice, and run content-first 2-page repair loop."""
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
                    min_font_pt=min_font,
                    min_margin_inches=min_margin,
                    min_line_spacing=min_line,
                    layout_actions=layout_actions,
                    adjustment_note=str(exc),
                ),
            )

    def _render_and_measure(d_cur: DraftResumeContent, p_cur: ResumePlan, spacing_step: int = 0) -> Tuple[Path, PDFVerificationResult]:
        with tempfile.TemporaryDirectory(prefix="ats_fit_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            docx_path = tmp_path / "tailored_resume.docx"
            pdf_out_dir = tmp_path / "pdf_out"
            render_v2_docx(
                d_cur, p_cur, store, docx_path,
                page_size=page_size, template_path=template_path,
            )
            note = tighten_docx_spacing_within_floor(docx_path, spacing_step)
            pdf_path = convert_docx_to_pdf_libreoffice(docx_path, pdf_out_dir, soffice_bin=soffice_bin)
            pages, selectable, chars, imgs, pdf_text = inspect_and_render_pdf(pdf_path, zoom=zoom)
            min_font, min_margin, min_line = inspect_docx_layout_constraints(docx_path)
            return docx_path, PDFVerificationResult(
                pdf_bytes=pdf_path.read_bytes(),
                docx_bytes=docx_path.read_bytes(),
                plain_text=build_plain_text_resume(d_cur, p_cur, store),
                page_count=pages,
                ats_text_selectable=selectable,
                chars_per_page=chars,
                page_images_png=imgs,
                min_font_pt=min_font,
                min_margin_inches=min_margin,
                min_line_spacing=min_line,
                layout_actions=list(layout_actions),
                adjustment_note=note,
            )

    _, result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    # Order: (1) variants long->medium->short on lowest-weight facts
    if result.page_count > target_pages:
        for role in work_plan.roles:
            for sp in role.subprojects:
                for pb in sp.bullets:
                    if fact_scores.get(pb.fact_id, 0.0) < 5.0 and pb.variant != "short":
                        pb.variant = "short"
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        layout_actions.append("Compressed lowest-weight bullet variants to short.")
        _, result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    # Order: (2) drop lowest-weight bullets / achievements
    while result.page_count > target_pages and work_plan.achievement_facts:
        dropped = work_plan.achievement_facts.pop()
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        layout_actions.append(f"Dropped achievement {dropped.fact_id} to maintain 2-page fit.")
        _, result = _render_and_measure(work_draft, work_plan, spacing_step=0)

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
        _, result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    # Order: (3) drop Projects section if still > 2 pages
    if result.page_count > target_pages and work_plan.projects_mode != "omitted":
        work_plan.projects_mode = "omitted"
        work_plan.projects = []
        work_plan.section_order = [s for s in work_plan.section_order if s != "projects"]
        work_draft = _sync_draft_to_plan_variants(work_draft, work_plan, store)
        layout_actions.append("Dropped Projects section to fit 2 pages.")
        _, result = _render_and_measure(work_draft, work_plan, spacing_step=0)

    # Order: (4) subtle padding/margin fit strictly within >=0.5in margins and >=1.0 line spacing
    for step in (1, 2):
        if result.page_count <= target_pages:
            break
        layout_actions.append(f"Applied floor-safe padding/margin step {step}.")
        _, result = _render_and_measure(work_draft, work_plan, spacing_step=step)

    result.layout_actions = layout_actions
    return work_draft, work_plan, result
