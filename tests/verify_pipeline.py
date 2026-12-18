"""V2 offline verification check for dynamic loop rendering and PyMuPDF inspection."""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doc_builder import build_plain_text_resume, render_v2_docx  # noqa: E402
from src.fact_bank import FactBankStore, validate_fact_bank_integrity  # noqa: E402
from src.jd_analyzer import analyze_jd_heuristic  # noqa: E402
from src.mapper import map_jd_to_evidence  # noqa: E402
from src.pdf_utils import (  # noqa: E402
    LibreOfficeNotFoundError,
    convert_docx_to_pdf_libreoffice,
    find_libreoffice_binary,
    inspect_and_render_pdf,
    inspect_docx_layout_constraints,
)
from src.planner import build_deterministic_plan  # noqa: E402
from src.verifier import verify_draft_resume, verify_static_invariants  # noqa: E402
from src.writer import write_resume_deterministic  # noqa: E402


def main() -> None:
    print("1. Validating V2 fact_bank & skills_ontology integrity...")
    store = copy.deepcopy(FactBankStore.load())
    errors = validate_fact_bank_integrity(store)
    assert errors == [], errors
    store.static_profile["contact"]["linkedin_url"] = "https://www.linkedin.com/in/viswatej-bhamidipati"
    store.static_profile["contact"]["github_url"] = "https://github.com/Viswatej19"

    print("2. Running deterministic CIBC pipeline...")
    jd_text = (ROOT / "tests" / "fixtures" / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)
    draft = write_resume_deterministic(jd, plan, store)
    rep = verify_draft_resume(draft, store)
    assert rep.passed, rep.violations

    with tempfile.TemporaryDirectory() as tmp:
        docx_path = Path(tmp) / "v2_cibc.docx"
        render_v2_docx(draft, plan, store, docx_path, page_size="Letter")
        min_font, min_margin, min_line = inspect_docx_layout_constraints(docx_path)
        assert min_font >= 10.0 and min_margin >= 0.5 and min_line >= 1.0
        txt = build_plain_text_resume(draft, plan, store)
        assert verify_static_invariants(txt, store) == []
        print(
            f"   OK: V2 dynamic DOCX rendered (font>={min_font}pt, "
            f"margin>={min_margin}in, line>={min_line}, est_lines={plan.estimated_lines})."
        )

        try:
            soffice = find_libreoffice_binary()
            pdf_path = convert_docx_to_pdf_libreoffice(docx_path, Path(tmp) / "pdf", soffice_bin=soffice)
            pages, selectable, chars, _, _, fill_pct, links = inspect_and_render_pdf(pdf_path)
            assert pages <= 2 and selectable
            print(f"   OK: LibreOffice PDF verified ({pages} pages, fill={fill_pct}%, links={len(links)}, chars={chars}).")
        except LibreOfficeNotFoundError as exc:
            print(f"   SKIPPED LibreOffice PDF check: {exc}")


if __name__ == "__main__":
    main()
