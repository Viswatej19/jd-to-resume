"""Tests for Stage F layout constraints across 20 randomized plans (LibreOffice skipped if absent)."""
from __future__ import annotations

import copy
import random
from pathlib import Path

import pytest

from src.doc_builder import render_v2_docx
from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd_heuristic
from src.layout import fit_and_render_resume
from src.mapper import map_jd_to_evidence
from src.pdf_utils import LibreOfficeNotFoundError, find_libreoffice_binary, inspect_docx_layout_constraints
from src.planner import build_deterministic_plan
from src.writer import write_resume_deterministic

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _store_with_links() -> FactBankStore:
    store = copy.deepcopy(FactBankStore.load())
    store.static_profile["contact"]["linkedin_url"] = "https://www.linkedin.com/in/viswatej-bhamidipati"
    store.static_profile["contact"]["github_url"] = "https://github.com/Viswatej19"
    return store


def test_20_randomized_plans_respect_floor_constraints(tmp_path: Path):
    """All 20 randomized plans must maintain >=10pt font, >=0.5in margins, >=1.0 line spacing."""
    rng = random.Random(42)
    store = _store_with_links()
    cibc_jd = analyze_jd_heuristic((FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8"), store)
    ai_jd = analyze_jd_heuristic((FIXTURES / "jd_agentic_ai_engineer.txt").read_text(encoding="utf-8"), store)

    for idx in range(20):
        jd = cibc_jd if idx % 2 == 0 else ai_jd
        cov = map_jd_to_evidence(jd, store)
        plan = build_deterministic_plan(jd, cov, store)
        for role in plan.roles:
            for sp in role.subprojects:
                for pb in sp.bullets:
                    pb.variant = rng.choice(["short", "medium", "long"])
        draft = write_resume_deterministic(jd, plan, store)
        page_size = "Letter" if idx % 2 == 0 else "A4"
        out_docx = tmp_path / f"rand_{idx}.docx"
        render_v2_docx(draft, plan, store, out_docx, page_size=page_size)

        min_font, min_margin, min_line = inspect_docx_layout_constraints(out_docx)
        assert min_font >= 10.0, f"Plan {idx}: font {min_font}pt < 10pt"
        assert min_margin >= 0.5, f"Plan {idx}: margin {min_margin}in < 0.5in"
        assert min_line >= 1.0, f"Plan {idx}: line spacing {min_line} < 1.0"


def test_20_randomized_plans_fit_two_pages_with_libreoffice():
    try:
        find_libreoffice_binary()
    except LibreOfficeNotFoundError:
        pytest.skip("LibreOffice (`soffice`) not installed on this host.")

    rng = random.Random(99)
    store = _store_with_links()
    cibc_jd = analyze_jd_heuristic((FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8"), store)
    ai_jd = analyze_jd_heuristic((FIXTURES / "jd_agentic_ai_engineer.txt").read_text(encoding="utf-8"), store)

    for idx in range(20):
        jd = cibc_jd if idx % 2 == 0 else ai_jd
        cov = map_jd_to_evidence(jd, store)
        plan = build_deterministic_plan(jd, cov, store)
        for role in plan.roles:
            for sp in role.subprojects:
                for pb in sp.bullets:
                    pb.variant = rng.choice(["short", "medium", "long"])
        draft = write_resume_deterministic(jd, plan, store)
        page_size = "Letter" if idx % 2 == 0 else "A4"

        _, _, pdf_res = fit_and_render_resume(draft, plan, jd, cov, store, page_size=page_size, target_pages=2)
        assert pdf_res.page_count <= 2
        assert pdf_res.min_font_pt >= 10.0
        assert pdf_res.min_margin_inches >= 0.5
        assert pdf_res.min_line_spacing >= 1.0
