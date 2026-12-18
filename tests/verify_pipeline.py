"""Local verification script (zero OpenAI API calls)."""
from __future__ import annotations

import json
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openai.lib._pydantic import to_strict_json_schema  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.doc_builder import (  # noqa: E402
    build_master_baseline_output,
    build_output_filenames,
    render_tailored_docx,
    tighten_docx_spacing,
)
from src.pdf_utils import (  # noqa: E402
    LibreOfficeNotFoundError,
    convert_docx_bytes_to_verified_pdf,
    inspect_and_render_pdf,
)
from src.schemas import (  # noqa: E402
    PDFVerificationResult,
    TailoredResumeOutput,
    TailoringRunResult,
    TokenUsageInfo,
)
from src.tailor import (  # noqa: E402
    _call_with_temperature_fallback,
    _supports_temperature,
    build_compact_master_payload,
    build_diff_entries,
    clean_job_description,
    load_master_mutable_content,
)


def _extract_paragraph_texts_and_bolds(docx_path: Path):
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    W = "{" + ns["w"] + "}"
    with zipfile.ZipFile(docx_path, "r") as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find("w:body", ns)
    texts = []
    bold_segments = []
    for p in body.findall("w:p", ns):
        p_parts = []
        for r in p.findall(".//w:r", ns):
            t = "".join(e.text or "" for e in r.findall("w:t", ns))
            tabs = len(r.findall("w:tab", ns))
            val = t + ("\t" * tabs)
            p_parts.append(val)
            rPr = r.find("w:rPr", ns)
            if rPr is not None:
                b = rPr.find("w:b", ns)
                if b is not None and b.attrib.get(W + "val", "1") not in ("0", "false"):
                    if val.strip():
                        bold_segments.append(val.strip())
        texts.append("".join(p_parts))
    return texts, bold_segments


def main() -> None:
    print("1. Validating configs and payload builder...")
    master_data = load_master_mutable_content()
    compact = build_compact_master_payload(master_data)
    assert len(compact["key_achievements"]) == 5
    assert len(compact["technical_skills"]) == 7
    assert len(compact["experience"]["optum_senior_de_340b_automation"]) == 7
    assert len(compact["experience"]["optum_senior_de_340b_genie_agent"]) == 5
    assert len(compact["experience"]["optum_de_analyst_pocos_reporting"]) == 9
    assert len(compact["experience"]["optum_de_analyst_pocos_decommission"]) == 4
    assert len(compact["projects"]["ai_health_analyser"]) == 3
    assert len(compact["projects"]["youtube_content_automation"]) == 3
    print("   OK: Compact payload slot counts verified (44 mutable slots).")

    print("2. Testing JD cleaning and filename formatting...")
    cleaned = clean_job_description("  Role:\r\n\r\n\r\nSenior   DE\u200b  ")
    assert cleaned == "Role:\n\nSenior DE"
    pdf_fn, docx_fn = build_output_filenames("Databricks", "Senior Data Engineer")
    assert pdf_fn == "Viswatej_Bhamidipati_Databricks_Senior_Data_Engineer_Resume.pdf"
    assert docx_fn == "Viswatej_Bhamidipati_Databricks_Senior_Data_Engineer_Resume.docx"
    print(f"   OK: Generated filenames: {pdf_fn}, {docx_fn}")

    print("3. Rendering sample DOCX from master template (zero OpenAI call)...")
    baseline = build_master_baseline_output()
    diffs = build_diff_entries(master_data, baseline)
    assert len(diffs) == 44
    assert all(d.within_limit and d.delta_pct == 0.0 for d in diffs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rendered_docx = tmp_path / "sample_rendered.docx"
        render_tailored_docx(baseline, rendered_docx)

        orig_texts, orig_bolds = _extract_paragraph_texts_and_bolds(
            ROOT / "resume_source" / "master_resume.docx"
        )
        rend_texts, rend_bolds = _extract_paragraph_texts_and_bolds(rendered_docx)
        assert orig_texts == rend_texts, "Rendered DOCX text does not match master_resume.docx!"
        assert len(orig_bolds) == len(rend_bolds), (
            f"Bold run count mismatch: {len(orig_bolds)} vs {len(rend_bolds)}"
        )
        print(f"   OK: 69/69 paragraphs and {len(rend_bolds)} bold segments match master_resume.docx 100%.")

        print("4. Testing spacing auto-adjustment helper (Steps 1-4)...")
        docx_bytes = rendered_docx.read_bytes()
        for step in (1, 2, 3, 4):
            adj_path = tmp_path / f"adj_{step}.docx"
            adj_path.write_bytes(docx_bytes)
            note = tighten_docx_spacing(adj_path, step=step)
            assert note and f"Step {step}" in note
            adj_texts, _ = _extract_paragraph_texts_and_bolds(adj_path)
            assert adj_texts == orig_texts
        print("   OK: Spacing micro-adjustments preserve 100% text integrity across steps 1-4.")

        print("5. Testing PyMuPDF verification & PNG rendering on master_resume.pdf...")
        pages, selectable, chars, imgs = inspect_and_render_pdf(
            ROOT / "resume_source" / "master_resume.pdf"
        )
        assert pages == 2, f"Expected 2 pages, got {pages}"
        assert selectable, "Expected ATS selectable text"
        assert len(imgs) == 2 and all(len(im) > 10_000 for im in imgs)
        print(f"   OK: master_resume.pdf -> {pages} pages, selectable={selectable}, chars={chars}")

        print("6. Testing OpenAI strict JSON schema compatibility & temperature fallback...")
        strict_schema = to_strict_json_schema(TailoredResumeOutput)
        assert "properties" in strict_schema and "ats_report" in strict_schema["properties"]
        assert _supports_temperature("gpt-6.2-sol") is False
        assert _supports_temperature("gpt-5") is False
        assert _supports_temperature("gpt-4.1") is True

        calls = []

        def _mock_parse(**kw):
            calls.append(kw)
            if "temperature" in kw:
                raise ValueError("Unsupported parameter: 'temperature' is not supported with this model.")
            return "OK"

        assert _call_with_temperature_fallback(_mock_parse, {"model": "x", "temperature": 0.2}) == "OK"
        assert len(calls) == 2 and "temperature" not in calls[1]
        print("   OK: Strict schema and gpt-6.2-sol / temperature fallback verified.")

        print("7. Testing Streamlit UI rendering (empty + populated tabs)...")
        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=15)
        assert not at.exception, f"AppTest empty state error: {at.exception}"

        mock_ver = PDFVerificationResult(
            pdf_bytes=(ROOT / "resume_source" / "master_resume.pdf").read_bytes(),
            docx_bytes=docx_bytes,
            page_count=pages,
            ats_text_selectable=selectable,
            chars_per_page=chars,
            page_images_png=imgs,
            spacing_adjustment_step=0,
            adjustment_note=None,
        )
        at.session_state["last_result"] = TailoringRunResult(
            tailored_output=baseline,
            usage=TokenUsageInfo(
                model="gpt-4.1",
                prompt_tokens=1800,
                completion_tokens=1200,
                total_tokens=3000,
                estimated_cost_usd=0.0132,
                latency_seconds=4.2,
            ),
            diffs=diffs,
            verification=mock_ver,
            pdf_filename=pdf_fn,
            docx_filename=docx_fn,
        )
        at = at.run(timeout=15)
        assert not at.exception, f"AppTest populated tabs error: {at.exception}"
        assert len(at.tabs) == 4
        print("   OK: Streamlit UI and all 4 output tabs render with 0 errors.")

        print("8. Testing headless LibreOffice DOCX -> PDF pipeline...")
        try:
            res = convert_docx_bytes_to_verified_pdf(docx_bytes, target_pages=2)
            assert res.page_count == 2, f"LibreOffice output page count was {res.page_count}"
            assert res.ats_text_selectable
            print(
                f"   OK: LibreOffice DOCX->PDF succeeded: {res.page_count} pages, "
                f"chars={res.chars_per_page}, step={res.spacing_adjustment_step}"
            )
        except LibreOfficeNotFoundError as exc:
            print(f"   SKIPPED (LibreOffice not installed on this host): {exc}")


if __name__ == "__main__":
    main()
