"""Tests for ATS text ordering, zero tables/textboxes, bullet glyph, and real hyperlinks."""
from __future__ import annotations

import copy
import zipfile
from pathlib import Path

from lxml import etree

from src.doc_builder import build_plain_text_resume, render_v2_docx
from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd_heuristic
from src.mapper import map_jd_to_evidence
from src.pdf_utils import inspect_docx_layout_constraints
from src.planner import build_deterministic_plan
from src.verifier import verify_static_invariants
from src.writer import write_resume_deterministic

FIXTURES = Path(__file__).resolve().parent / "fixtures"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _store_with_links() -> FactBankStore:
    store = copy.deepcopy(FactBankStore.load())
    store.static_profile["contact"]["linkedin_url"] = "https://www.linkedin.com/in/viswatej-bhamidipati"
    store.static_profile["contact"]["github_url"] = "https://github.com/Viswatej19"
    return store


def test_ats_docx_structure_hyperlinks_bullets_and_reading_order(tmp_path: Path):
    store = _store_with_links()
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)
    draft = write_resume_deterministic(jd, plan, store)

    out_docx = tmp_path / "ats_test.docx"
    render_v2_docx(draft, plan, store, out_docx, page_size="Letter")

    with zipfile.ZipFile(out_docx, "r") as z:
        doc_xml = etree.fromstring(z.read("word/document.xml"))
        rels_xml = etree.fromstring(z.read("word/_rels/document.xml.rels"))

    body = doc_xml.find(f"{{{W_NS}}}body")
    assert body is not None

    # No tables, no text boxes, no floating images
    assert body.findall(f".//{{{W_NS}}}tbl") == []
    assert body.findall(f".//{{{W_NS}}}txbxContent") == []

    # Check standard bullet U+2022 and zero legacy U+25B8 (▸)
    paragraphs = body.findall(f"{{{W_NS}}}p")
    full_text = "\n".join(
        "".join(t.text or "" for t in p.findall(f".//{{{W_NS}}}t"))
        for p in paragraphs
    )
    assert "•" in full_text
    assert "▸" not in full_text

    # Verify reading order
    idx_name = full_text.index("VISWATEJ BHAMIDIPATI")
    idx_sum = full_text.index("PROFESSIONAL SUMMARY")
    idx_skills = full_text.index("TECHNICAL SKILLS")
    idx_exp = full_text.index("PROFESSIONAL EXPERIENCE")
    idx_edu = full_text.index("EDUCATION")
    idx_cert = full_text.index("CERTIFICATIONS")
    assert idx_name < idx_sum < idx_skills < idx_exp < idx_edu < idx_cert

    # Verify real <w:hyperlink> elements and external URL targets
    hyperlinks = body.findall(f".//{{{W_NS}}}hyperlink")
    assert len(hyperlinks) == 3  # email, LinkedIn, GitHub
    rel_targets = {
        rel.attrib["Id"]: rel.attrib.get("Target", "")
        for rel in rels_xml
    }
    linked_urls = {rel_targets[h.attrib[f"{{{R_NS}}}id"]] for h in hyperlinks}
    assert "mailto:viswatejbhamidipati@gmail.com" in linked_urls
    assert "https://www.linkedin.com/in/viswatej-bhamidipati" in linked_urls
    assert "https://github.com/Viswatej19" in linked_urls

    # Verify layout floors and static invariants
    min_font, min_margin, min_line = inspect_docx_layout_constraints(out_docx)
    assert min_font >= 10.0
    assert min_margin >= 0.5
    assert min_line >= 1.0

    inv_violations = verify_static_invariants(full_text, store)
    assert inv_violations == [], f"Immutable invariant violations: {inv_violations}"

    # Verify plain-text export contains URLs and sections cleanly
    txt = build_plain_text_resume(draft, plan, store)
    assert "https://www.linkedin.com/in/viswatej-bhamidipati" in txt
    assert "https://github.com/Viswatej19" in txt
    assert "▸" not in txt
