"""Tests for fact_bank.json, skills_ontology.json, and static_profile.json integrity."""
from __future__ import annotations

import copy
from pathlib import Path

from src.fact_bank import FactBankStore, validate_fact_bank_integrity


def test_fact_bank_integrity_zero_errors():
    store = FactBankStore.load()
    errors = validate_fact_bank_integrity(store)
    assert errors == [], f"Fact bank integrity violations: {errors}"


def test_every_evidenced_skill_has_linked_facts():
    store = FactBankStore.load()
    evidenced = store.evidenced_skills_with_facts()
    assert len(evidenced) >= 20
    for skill_name, fact_ids in evidenced.items():
        assert len(fact_ids) >= 1, f"Evidenced skill '{skill_name}' has no linked facts"


def test_unevidenced_skills_flagged_by_default():
    store = FactBankStore.load()
    unevidenced = set(store.unevidenced_skill_names())
    for expected in ("Snowflake", "Pinecone", "Kafka", "Autosys", "Informatica", "Netezza", "PL/SQL"):
        assert expected in unevidenced, f"Expected '{expected}' to be unevidenced"


def test_missing_or_invalid_profile_links_blocked():
    store = FactBankStore.load()
    ok, missing = store.has_valid_profile_links()
    assert ok and missing == []
    assert store.static_profile["contact"]["linkedin_url"] == "https://www.linkedin.com/in/viswatejbhamidipatiprofile"
    assert store.static_profile["contact"]["github_url"] == "https://github.com/Viswatej19"

    bad_store = copy.deepcopy(store)
    bad_store.static_profile["contact"]["linkedin_url"] = "linkedin.com"
    bad_store.static_profile["contact"]["github_url"] = ""
    ok2, missing2 = bad_store.has_valid_profile_links()
    assert not ok2
    assert set(missing2) == {"linkedin_url", "github_url"}


def test_evidence_intake_adds_fact_and_persists_to_temp_files(tmp_path: Path):
    store = FactBankStore.load()
    fb_tmp = tmp_path / "fact_bank.json"
    ont_tmp = tmp_path / "skills_ontology.json"
    prof_tmp = tmp_path / "static_profile.json"
    fb_tmp.write_text(store.fact_bank_path.read_text(encoding="utf-8"), encoding="utf-8")
    ont_tmp.write_text(store.ontology_path.read_text(encoding="utf-8"), encoding="utf-8")
    prof_tmp.write_text(store.static_profile_path.read_text(encoding="utf-8"), encoding="utf-8")

    local_store = FactBankStore.load(fb_tmp, ont_tmp, prof_tmp)
    new_fact = local_store.add_candidate_evidence_fact(
        role_id="optum_senior_de",
        project_id="340b_automation",
        raw="Monitored daily Databricks job SLAs and resolved pipeline incidents in production.",
        skills=["Azure Databricks", "Production Support"],
        capabilities=["production-support", "monitoring-observability"],
    )
    assert new_fact.id == "F-INTAKE-001"
    assert new_fact.proof_level == "stated_by_candidate"

    reloaded = FactBankStore.load(fb_tmp, ont_tmp, prof_tmp)
    assert "F-INTAKE-001" in reloaded.facts_by_id
    assert reloaded.ontology_by_canonical["Production Support"].status == "evidenced"
