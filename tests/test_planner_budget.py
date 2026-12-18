"""Tests for Stage C line-budgeted Selector/Planner and domain-aware compression."""
from __future__ import annotations

from pathlib import Path

from src.fact_bank import FactBankStore
from src.jd_analyzer import analyze_jd_heuristic
from src.mapper import map_jd_to_evidence
from src.planner import DEFAULT_LINE_BUDGET, build_deterministic_plan, estimate_plan_lines

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_cibc_plan_budget_and_genie_projects_compression():
    store = FactBankStore.load()
    jd_text = (FIXTURES / "jd_cibc_data_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    assert not jd.is_ai_heavy

    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)

    assert plan.estimated_lines <= DEFAULT_LINE_BUDGET
    assert estimate_plan_lines(plan, store) <= DEFAULT_LINE_BUDGET

    # Subprojects reordered: 340b_automation before 340b_genie_agent
    senior_role = next(r for r in plan.roles if r.role_id == "optum_senior_de")
    assert senior_role.subprojects[0].subproject_id == "340b_automation"

    # Genie compressed to <= 3 bullets
    genie_sp = next(sp for sp in senior_role.subprojects if sp.subproject_id == "340b_genie_agent")
    assert len(genie_sp.bullets) <= 3

    # Independent projects omitted/compressed for pure DE role, and no AI/GenAI skills row
    assert plan.projects_mode in ("omitted", "compact")
    assert not any("AI / GenAI" in g.category_label for g in plan.skill_groups)


def test_agentic_ai_jd_keeps_projects_and_ai_skills():
    store = FactBankStore.load()
    jd_text = (FIXTURES / "jd_agentic_ai_engineer.txt").read_text(encoding="utf-8")
    jd = analyze_jd_heuristic(jd_text, store)
    assert jd.is_ai_heavy

    cov = map_jd_to_evidence(jd, store)
    plan = build_deterministic_plan(jd, cov, store)

    assert plan.estimated_lines <= DEFAULT_LINE_BUDGET
    assert plan.projects_mode == "full"
    assert len(plan.projects) == 2
    assert any("AI / GenAI" in g.category_label for g in plan.skill_groups)
