"""Tests for Stage G deterministic scoring, gap reporting, and baseline comparison."""
from __future__ import annotations

import json
from pathlib import Path

from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd_heuristic
from src.mapper import map_jd_to_evidence
from src.planner import build_deterministic_plan
from src.scoring import (
    build_application_assist_deterministic,
    build_match_report,
    draft_to_section_texts,
)
from src.schemas import DraftResumeContent, WrittenProject, WrittenRole, WrittenSentence, WrittenSkillRow, WrittenSubproject
from src.writer import write_resume_deterministic

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


def _master_v1_as_draft(store: FactBankStore) -> DraftResumeContent:
    """Represent original master resume (pre-V2) to verify V2 beats it on CIBC JD."""
    import zipfile
    import xml.etree.ElementTree as ET

    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(ROOT / "resume_source" / "master_resume.docx", "r") as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find("w:body", ns)
    paras = ["".join(t.text or "" for t in p.findall(".//w:t", ns)) for p in body.findall("w:p", ns)]

    return DraftResumeContent(
        headline=paras[1],
        summary_sentences=[WrittenSentence(text=paras[4], source_fact_ids=["F-340B-001"])],
        achievements=[WrittenSentence(text=paras[i], source_fact_ids=["F-CAREER-001"]) for i in range(6, 11)],
        skill_rows=[WrittenSkillRow(category_label="Master", skills=[paras[i] for i in range(12, 19)])],
        roles=[
            WrittenRole(
                role_id="optum_senior_de",
                subprojects=[
                    WrittenSubproject(
                        subproject_id="340b_automation",
                        bullets=[WrittenSentence(text=paras[i], source_fact_ids=["F-340B-001"]) for i in range(23, 30)],
                    ),
                    WrittenSubproject(
                        subproject_id="340b_genie_agent",
                        bullets=[WrittenSentence(text=paras[i], source_fact_ids=["F-GENIE-001"]) for i in range(31, 36)],
                    ),
                ],
            ),
            WrittenRole(
                role_id="optum_de_analyst",
                subprojects=[
                    WrittenSubproject(
                        subproject_id="pocos_reporting_migration",
                        bullets=[WrittenSentence(text=paras[i], source_fact_ids=["F-POCOS-001"]) for i in range(39, 48)],
                    ),
                    WrittenSubproject(
                        subproject_id="pocos_decommission_automation",
                        bullets=[WrittenSentence(text=paras[i], source_fact_ids=["F-DECOM-001"]) for i in range(49, 53)],
                    ),
                ],
            ),
        ],
        projects=[
            WrittenProject(
                project_id="ai_health_analyser",
                bullets=[WrittenSentence(text=paras[i], source_fact_ids=["F-PROJ-HEALTH-001"]) for i in range(55, 58)],
            ),
            WrittenProject(
                project_id="youtube_content_automation",
                bullets=[WrittenSentence(text=paras[i], source_fact_ids=["F-PROJ-YT-001"]) for i in range(59, 62)],
            ),
        ],
    )


def test_cibc_v2_coverage_and_master_comparison():
    store = FactBankStore.load()
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)
    v2_draft = write_resume_deterministic(jd, plan, store)
    v2_report = build_match_report(jd, cov, v2_draft, store)

    assert v2_report.must_have_coverage >= 0.85, (
        f"Expected must_have_coverage >= 0.85, got {v2_report.must_have_coverage}"
    )
    assert v2_report.first_screen_score >= 0.70

    # Verify required CIBC terms appear in appropriate truthful context
    full_v2 = " ".join(draft_to_section_texts(v2_draft, store).values()).lower()
    for term in (
        "monitoring",
        "troubleshooting",
        "metadata",
        "data governance",
        "production",
        "lakehouse",
        "data quality",
        "operational reliability",
    ):
        assert term in full_v2, f"Expected term '{term}' in V2 resume output"

    # Compare against original master V1 on missing operational/monitoring/metadata terms
    v1_draft = _master_v1_as_draft(store)
    v1_report = build_match_report(jd, cov, v1_draft, store)
    v1_hits = {h.phrase.lower(): h.count for h in v1_report.keyword_hits}
    v2_hits = {h.phrase.lower(): h.count for h in v2_report.keyword_hits}
    assert v1_hits.get("monitoring", 0) == 0 and v2_hits.get("monitoring", 0) >= 1
    assert v1_hits.get("metadata management", 0) == 0 and v2_hits.get("metadata management", 0) >= 1

    # Years gap note & Application Assist check
    assert v2_report.years_gap_note and "4.5 years" in v2_report.years_gap_note
    assist = build_application_assist_deterministic(jd, v2_report, store)
    assert len(assist.recruiter_message.split()) <= 125
    assert len(assist.talking_points) == 5
    assert len(assist.screening_qas) == 10
