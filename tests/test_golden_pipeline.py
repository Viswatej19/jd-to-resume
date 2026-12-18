"""Golden end-to-end pipeline test with mocked OpenAI responses and CIBC acceptance criteria."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd_heuristic
from src.mapper import map_jd_to_evidence
from src.planner import build_deterministic_plan
from src.scoring import build_application_assist_deterministic, build_match_report
from src.tailor import run_v2_pipeline
from src.writer import write_resume_deterministic

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class _MockResponses:
    def __init__(self, map_by_schema):
        self._map = map_by_schema

    def parse(self, **kwargs):
        fmt = kwargs["text_format"]
        assert "temperature" not in kwargs or fmt is not None
        payload = self._map[fmt]
        return SimpleNamespace(
            id=f"req_mock_{fmt.__name__}",
            output_parsed=payload,
            usage=SimpleNamespace(input_tokens=600, output_tokens=300, total_tokens=900),
        )


class _MockOpenAIClient:
    def __init__(self, map_by_schema):
        self.responses = _MockResponses(map_by_schema)


def test_golden_cibc_pipeline_end_to_end(tmp_path: Path):
    store = copy.deepcopy(FactBankStore.load())
    store.static_profile["contact"]["linkedin_url"] = "https://www.linkedin.com/in/viswatej-bhamidipati"
    store.static_profile["contact"]["github_url"] = "https://github.com/Viswatej19"

    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")

    # Build golden recorded structured responses deterministically
    golden_jd = analyze_jd_heuristic(jd_text, store)
    golden_cov = map_jd_to_evidence(golden_jd, store)
    golden_plan = build_deterministic_plan(golden_jd, golden_cov, store)
    golden_draft = write_resume_deterministic(golden_jd, golden_plan, store)
    golden_report = build_match_report(golden_jd, golden_cov, golden_draft, store)
    golden_assist = build_application_assist_deterministic(golden_jd, golden_report, store)

    mock_client = _MockOpenAIClient(
        {
            type(golden_jd): golden_jd,
            type(golden_plan): golden_plan,
            type(golden_draft): golden_draft,
            type(golden_assist): golden_assist,
        }
    )

    result = run_v2_pipeline(
        jd_text,
        store=store,
        api_key="sk-test-mock-key-not-real",
        model="gpt-6.2-sol",
        use_responses_api=True,
        company_name="CIBC India",
        target_role="Data Engineer",
        page_size="Letter",
        cache_dir=tmp_path / "jd_cache",
        client=mock_client,
    )

    # CIBC Acceptance Criteria checks:
    assert result.verification_report.passed, result.verification_report.violations
    assert result.match_report.must_have_coverage >= 0.85
    assert result.usage.model == "gpt-6.2-sol"
    assert result.usage.pricing_is_fallback is False
    assert result.usage.total_tokens == 3600

    # Top of page 1 contains core stack in summary & skills
    summary_and_skills = (
        " ".join(s.text for s in result.draft.summary_sentences)
        + " "
        + " ".join(f"{r.category_label}: {', '.join(r.skills)}" for r in result.draft.skill_rows)
    ).lower()
    for core_kw in ("databricks", "pyspark", "spark sql", "adf", "adls", "delta lake", "medallion", "data quality", "github"):
        assert core_kw in summary_and_skills, f"Missing '{core_kw}' in top of page 1"

    # Genie <= 3 bullets, AI skills removed, Projects omitted or at most 1 compact line
    senior_role = next(r for r in result.draft.roles if r.role_id == "optum_senior_de")
    genie_sp = next(sp for sp in senior_role.subprojects if sp.subproject_id == "340b_genie_agent")
    assert len(genie_sp.bullets) <= 3
    assert result.plan.projects_mode in ("omitted", "compact")
    assert not any("AI / GenAI" in r.category_label for r in result.draft.skill_rows)

    # Honest gaps & Evidence Intake questions generated
    gap_texts = " ".join(g.requirement_text.lower() for g in result.match_report.gap_list)
    assert "kafka" in gap_texts or "streaming" in gap_texts
    assert len(result.coverage_map.intake_questions) >= 3

    # Stable reproducibility check on second run (JD cache hit)
    result2 = run_v2_pipeline(
        jd_text,
        store=store,
        api_key="sk-test-mock-key-not-real",
        model="gpt-6.2-sol",
        use_responses_api=True,
        company_name="CIBC India",
        target_role="Data Engineer",
        page_size="Letter",
        cache_dir=tmp_path / "jd_cache",
        client=mock_client,
    )
    assert result.pdf_result.plain_text == result2.pdf_result.plain_text


def test_streamlit_v2_ui_blocks_missing_links_and_renders_6_tabs():
    """AppTest verifies invalid links block tailoring and all 6 tabs render cleanly."""
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=15)
    assert not at.exception, f"AppTest boot error: {at.exception}"

    # When invalid override URL is set, Tailor button disables
    at.session_state["override_linkedin_url"] = "linkedin.com"
    at.session_state["links_confirmed"] = False
    at = at.run(timeout=15)
    tailor_btn = [b for b in at.button if "Tailor Resume" in b.label][0]
    assert tailor_btn.disabled is True

    store = copy.deepcopy(FactBankStore.load())
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    res = run_v2_pipeline(jd_text, store=store, allow_missing_links=False)

    at.session_state["override_linkedin_url"] = "https://www.linkedin.com/in/viswatejbhamidipatiprofile"
    at.session_state["override_github_url"] = "https://github.com/Viswatej19"
    at.session_state["links_confirmed"] = True
    at.session_state["v2_result"] = res
    at = at.run(timeout=15)
    assert not at.exception, f"AppTest populated error: {at.exception}"
    assert len(at.tabs) == 6
