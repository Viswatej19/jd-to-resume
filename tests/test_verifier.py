"""Unit tests for the Stage E deterministic Verifier."""
from __future__ import annotations

from pathlib import Path

from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd_heuristic
from src.mapper import map_jd_to_evidence
from src.planner import build_deterministic_plan
from src.schemas import WrittenSentence
from src.verifier import verify_draft_resume, verify_static_invariants
from src.writer import write_resume_deterministic

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _make_clean_cibc_draft():
    store = FactBankStore.load()
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)
    draft = write_resume_deterministic(jd, plan, store)
    return store, draft


def test_clean_cibc_draft_passes_verifier():
    store, draft = _make_clean_cibc_draft()
    report = verify_draft_resume(draft, store)
    assert report.passed, f"Unexpected verifier failures: {report.violations}"


def test_fabricated_metric_blocked():
    store, draft = _make_clean_cibc_draft()
    draft.roles[0].subprojects[0].bullets[0] = WrittenSentence(
        text="Built trigger-based ADF pipelines ingesting 99% of Oracle tables in 12 minutes.",
        source_fact_ids=["F-340B-001"],
    )
    report = verify_draft_resume(draft, store)
    assert not report.passed
    assert any(v.rule == "number_guard" for v in report.violations)


def test_kafka_and_netezza_blocked():
    store, draft = _make_clean_cibc_draft()
    draft.roles[0].subprojects[0].bullets[0] = WrittenSentence(
        text="Built Kafka streaming pipelines ingesting Oracle data into ADLS.",
        source_fact_ids=["F-340B-001"],
    )
    draft.roles[1].subprojects[0].bullets[0] = WrittenSentence(
        text="Led Netezza to Databricks migration across platforms.",
        source_fact_ids=["F-POCOS-007"],
    )
    report = verify_draft_resume(draft, store)
    assert not report.passed
    msgs = " ".join(v.message for v in report.violations)
    assert "Kafka" in msgs
    assert "Netezza" in msgs


def test_five_plus_years_blocked():
    store, draft = _make_clean_cibc_draft()
    draft.summary_sentences[0] = WrittenSentence(
        text="Data Engineer with 5+ years of experience building Azure Databricks and PySpark pipelines.",
        source_fact_ids=["F-340B-002", "F-340B-004"],
    )
    report = verify_draft_resume(draft, store)
    assert not report.passed
    assert any(v.rule == "years_guard" for v in report.violations)


def test_bridge_without_supporting_fact_blocked():
    store, draft = _make_clean_cibc_draft()
    # F-340B-001 (Oracle/ADF/ADLS) has zero metadata-management capability -> bridge blocked
    draft.roles[0].subprojects[0].bullets[0] = WrittenSentence(
        text="Implemented metadata management for Oracle to ADLS pipelines using ADF.",
        source_fact_ids=["F-340B-001"],
    )
    report = verify_draft_resume(draft, store)
    assert not report.passed
    assert any(v.rule == "entity_guard" and "Metadata Management" in v.message for v in report.violations)


def test_cert_tampering_blocked():
    store, _ = _make_clean_cibc_draft()
    tampered_text = (
        "Viswatej Bhamidipati\n"
        "Senior Data Engineering Analyst\nJan 2026 – Present\nOptum | UnitedHealth Group\n"
        "Data Engineering Analyst\nJuly 2022 – Jan 2026\n"
        "B. Tech in Information Technology JNTUH\n"
        "Microsoft Certified: Azure Data Engineer Associate (DP-203)\n"
        "Microsoft Certified: Azure AI Engineer Associate (AI-102)\n"
        "Microsoft Certified: Power BI Data Analyst (PL-300)\n"
        "Agentic AI Certification — IIT Madras\n"  # Removed "(Ongoing)"!
    )
    violations = verify_static_invariants(tampered_text, store)
    assert any(v.rule == "immutable_guard" and "Ongoing" in v.message for v in violations)


def test_verb_meaning_shift_emits_warning_not_hard_failure():
    store, draft = _make_clean_cibc_draft()
    # F-POCOS-001 raw uses "Led", shifting to "Owned" triggers warning (not hard failure)
    draft.roles[1].subprojects[0].bullets[0] = WrittenSentence(
        text="Owned the POCOS enterprise reporting platform end to end, delivering enhancements and production releases with onshore teams.",
        source_fact_ids=["F-POCOS-001"],
    )
    report = verify_draft_resume(draft, store)
    assert report.passed, f"Expected warning only, got: {report.violations}"
    assert any(v.rule == "verb_meaning_shift" and v.severity == "warning" for v in report.violations)


def test_unconfirmed_production_support_and_resiliency_blocked():
    store, draft = _make_clean_cibc_draft()
    draft.roles[0].subprojects[0].bullets[0] = WrittenSentence(
        text="Provided production support and operational resiliency for ADF Oracle ingestion pipelines.",
        source_fact_ids=["F-340B-001"],
    )
    report = verify_draft_resume(draft, store)
    assert not report.passed
    msgs = " ".join(v.message for v in report.violations)
    assert "Production Support" in msgs or "Operational Resiliency" in msgs


def test_style_lints_and_metric_cap_blocked():
    store, draft = _make_clean_cibc_draft()
    # Repeat 70% three times across sections
    draft.summary_sentences[1] = WrittenSentence(
        text="Delivered 70% faster 340B processing using Databricks Workflows and PySpark.",
        source_fact_ids=["F-340B-002"],
    )
    draft.achievements[0] = WrittenSentence(
        text="Delivered 70% faster 340B processing with PySpark.",
        source_fact_ids=["F-340B-002"],
    )
    draft.roles[0].subprojects[0].bullets[1] = WrittenSentence(
        text="Migrated Python containers to Databricks Workflows running PySpark, 70% faster.",
        source_fact_ids=["F-340B-002"],
    )
    report = verify_draft_resume(draft, store)
    assert not report.passed
    assert any(v.rule == "style_metric_cap" and "70%" in v.message for v in report.violations)
