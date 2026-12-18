"""Tests for B1, Q1-Q7 follow-up fixes and acceptance criteria."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from docxtpl import DocxTemplate

from src.doc_builder import (
    DEFAULT_TEMPLATE_PATH,
    assert_no_dict_method_names,
    build_render_context,
    extract_docx_plain_text,
    render_v2_docx,
)
from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd_heuristic
from src.layout import fit_and_render_resume
from src.mapper import map_jd_to_evidence
from src.pdf_utils import LibreOfficeNotFoundError, find_libreoffice_binary
from src.planner import build_deterministic_plan
from src.scoring import build_application_assist_deterministic, build_match_report
from src.tailor import run_v2_pipeline
from src.verifier import KEY_METRICS_CAPPED, verify_rendered_text_integrity
from src.writer import write_resume_deterministic

FIXTURES = Path(__file__).resolve().parent / "fixtures"

FORBIDDEN_GARBAGE = [
    "<built-in",
    "object at 0x",
    "{{",
    "}}",
    "{%",
    "%}",
    "undefined",
    "[object",
    "NaN",
]


class _MockResponses:
    def __init__(self, map_by_schema):
        self._map = map_by_schema

    def parse(self, **kwargs):
        fmt = kwargs["text_format"]
        return SimpleNamespace(
            id=f"req_mock_{fmt.__name__}",
            output_parsed=self._map[fmt],
            usage=SimpleNamespace(input_tokens=600, output_tokens=300, total_tokens=900),
        )


class _MockOpenAIClient:
    def __init__(self, map_by_schema):
        self.responses = _MockResponses(map_by_schema)


def _run_mocked_cibc(tmp_path: Path):
    store = copy.deepcopy(FactBankStore.load())
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)
    draft = write_resume_deterministic(jd, plan, store)
    rep = build_match_report(jd, cov, draft, store)
    assist = build_application_assist_deterministic(jd, rep, store)

    client = _MockOpenAIClient(
        {type(jd): jd, type(plan): plan, type(draft): draft, type(assist): assist}
    )
    res = run_v2_pipeline(
        jd_text,
        store=store,
        api_key="sk-mock",
        model="gpt-6.2-sol",
        use_responses_api=True,
        company_name="CIBC India",
        target_role="Data Engineer",
        cache_dir=tmp_path / "cache",
        client=client,
    )
    return store, res


@pytest.fixture(scope="module")
def cibc_run(tmp_path_factory: pytest.TempPathFactory):
    return _run_mocked_cibc(tmp_path_factory.mktemp("cibc_shared"))


def test_no_template_garbage(cibc_run, tmp_path: Path):
    store, res = cibc_run
    docx_path = tmp_path / "out.docx"
    docx_path.write_bytes(res.pdf_result.docx_bytes)
    docx_txt = extract_docx_plain_text(docx_path)

    for text_blob in (docx_txt, res.pdf_result.plain_text):
        for bad in FORBIDDEN_GARBAGE:
            assert bad not in text_blob, f"Found forbidden artifact '{bad}'"
        assert not re.search(r"\bNone\b", text_blob)
        assert verify_rendered_text_integrity(text_blob, res.draft, store) == []

    # Verify the gate actually catches injected <built-in garbage
    issues = verify_rendered_text_integrity(
        "TECHNICAL SKILLS\nLanguages: <built-in method values of dict object at 0x123>",
        res.draft,
        store,
    )
    assert any(v.rule == "render_garbage_guard" for v in issues)


def test_context_keys_not_dict_methods(tmp_path: Path):
    store = FactBankStore.load()
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)
    draft = write_resume_deterministic(jd, plan, store)

    tpl = DocxTemplate(str(DEFAULT_TEMPLATE_PATH))
    ctx = build_render_context(tpl, draft, plan, store)
    assert_no_dict_method_names(ctx)

    with pytest.raises(ValueError, match="clashes with dict.values"):
        assert_no_dict_method_names({"skill_rows": [{"label": "X", "values": "Y"}]})


def test_skills_rows_populated(cibc_run):
    store, res = cibc_run
    assert len(res.draft.skill_rows) == 6
    for row in res.draft.skill_rows:
        assert len(row.skills) >= 3, f"Row '{row.category_label}' has < 3 skills: {row.skills}"
        for sk in row.skills:
            assert store.ontology_by_canonical[sk].status == "evidenced"
            assert len(store.skill_linked_fact_ids(sk)) >= 1


def test_page_fill(cibc_run):
    try:
        find_libreoffice_binary()
    except LibreOfficeNotFoundError:
        pytest.skip("LibreOffice (`soffice`) not installed on this host.")

    _, res = cibc_run
    pdf_res = res.pdf_result
    assert pdf_res.page_count == 2
    assert pdf_res.page2_fill_pct is not None and pdf_res.page2_fill_pct >= 85.0, (
        f"Expected page 2 fill >= 85%, got {pdf_res.page2_fill_pct}%"
    )
    assert pdf_res.min_font_pt >= 10.0
    assert pdf_res.min_margin_inches >= 0.5
    assert pdf_res.min_line_spacing >= 1.0


def test_dropped_facts_readded(tmp_path: Path):
    try:
        find_libreoffice_binary()
    except LibreOfficeNotFoundError:
        pytest.skip("LibreOffice (`soffice`) not installed on this host.")

    store = FactBankStore.load()
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    cov = map_jd_to_evidence(jd, store)

    # Create an artificially tight plan with minimal bullets per subproject
    tight_plan = build_deterministic_plan(jd, cov, store)
    for role in tight_plan.roles:
        for sp in role.subprojects:
            sp.bullets = sp.bullets[:2]
    tight_count = sum(len(sp.bullets) for r in tight_plan.roles for sp in r.subprojects)
    tight_draft = write_resume_deterministic(jd, tight_plan, store)

    _, roomy_plan, roomy_res = fit_and_render_resume(
        tight_draft, tight_plan, jd, cov, store, target_pages=2, min_page2_fill_pct=85.0
    )
    roomy_count = sum(len(sp.bullets) for r in roomy_plan.roles for sp in r.subprojects)
    assert roomy_count > tight_count
    assert roomy_res.page_count == 2


def test_section_placement(cibc_run):
    _, res = cibc_run
    txt = res.pdf_result.plain_text

    assert txt.index("KEY ACHIEVEMENTS") < txt.index("PROFESSIONAL EXPERIENCE")

    # CI/CD bullet under 340B Automation, NOT under Genie / CE Portal
    idx_auto = txt.index("340B Automation (TPS & MVP Programs)")
    idx_ce = txt.index("340B CE Portal: Curated Data Product on Unity Catalog")
    idx_pocos = txt.index("Data Engineering Analyst | POCOS Application")

    auto_block = txt[idx_auto:idx_ce]
    ce_block = txt[idx_ce:idx_pocos]

    assert "GitHub Actions" in auto_block and "CI/CD" in auto_block
    assert "GitHub Actions" not in ce_block
    assert "Genie agent" in ce_block


def test_keyword_audit_cibc(cibc_run):
    _, res = cibc_run
    full_lower = res.pdf_result.plain_text.lower()

    must_appear = [
        "lakehouse",
        "metadata management",
        "data governance",
        "monitoring",
        "troubleshooting",
        "performance tuning",
        "orchestration",
        "data quality controls",
        "secure data handling",
        "data-access compliance",
        "production",
        "github",
        "ci/cd",
        "oracle",
        "teradata",
        "adls",
        "azure data factory",
        "delta lake",
        "medallion architecture",
        "pyspark",
        "spark sql",
        "etl/elt",
        "ingestion",
    ]
    for phrase in must_appear:
        assert phrase in full_lower, f"Required CIBC phrase missing: '{phrase}'"

    must_stay_absent = [
        "production support",
        "on-call",
        "operational resiliency",
        "operational reliability",
        "encryption",
        "data masking",
        "rbac",
        "streaming",
        "kafka",
        "autosys",
        "informatica",
        "netezza",
        "pl/sql",
        "api-based ingestion",
        "vendor management",
        "regulatory compliance",
        "hipaa",
        "phi",
    ]
    for forbidden in must_stay_absent:
        assert not re.search(rf"(?<![A-Za-z0-9_]){re.escape(forbidden)}(?![A-Za-z0-9_])", full_lower), (
            f"Unconfirmed claim '{forbidden}' leaked into resume!"
        )
    assert not re.search(r"\bprivacy\b", full_lower)
    assert not re.search(r"\bsla\b|\bslas\b|\bincident\b", full_lower)


def test_metric_repetition(cibc_run):
    _, res = cibc_run
    # Exclude contact line (phone number digits) and check standalone metric counts
    body_lines = [ln for ln in res.pdf_result.plain_text.splitlines() if "+91-" not in ln]
    body_txt = "\n".join(body_lines)
    for metric in KEY_METRICS_CAPPED:
        count = len(
            re.findall(rf"(?<![A-Za-z0-9]){re.escape(metric)}(?![A-Za-z0-9])", body_txt)
        )
        assert count <= 2, f"Metric '{metric}' repeated {count} times (max 2 allowed)."


def test_links_clickable(cibc_run):
    try:
        find_libreoffice_binary()
    except LibreOfficeNotFoundError:
        pytest.skip("LibreOffice (`soffice`) not installed on this host.")

    _, res = cibc_run
    uris = res.pdf_result.link_urls
    assert "mailto:viswatejbhamidipati@gmail.com" in uris
    assert "https://www.linkedin.com/in/viswatejbhamidipatiprofile" in uris
    assert "https://github.com/Viswatej19" in uris
