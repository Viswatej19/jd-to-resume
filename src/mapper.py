"""Stage B: Deterministic Evidence Mapper linking JD requirements to verified fact IDs."""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple

from src.fact_bank import FactBankStore
from src.schemas import (
    CoverageItem,
    CoverageMap,
    EvidenceIntakeQuestion,
    JDProfile,
    JDRequirement,
)

# Deterministic theme/capability rules matching JD requirements to fact capabilities
# Note: production support, operational resiliency, on-call, encryption/masking/RBAC, privacy/regulatory
# are intentionally NOT matched unless added via Evidence Intake (Q4).
CAPABILITY_PATTERNS: List[Tuple[str, str, bool]] = [
    (r"production-grade|production release", "production-grade", False),
    (r"monitoring|observab|troubleshooting|debug", "monitoring-observability", True),
    (r"metadata management|data catalog|naming standard", "metadata-management", True),
    (r"secure data|data access compliance|data-access compliance|access provisioning", "secure-data-handling", True),
    (r"data governance|governance", "data-governance", False),
    (r"relationship|business partner|technology.*partner|stakeholder|communication", "relationship-management", True),
    (r"communication|explain.*concept|collaborat|onshore|kt", "collaboration", False),
    (r"lakehouse|medallion|bronze|silver|gold", "lakehouse", False),
    (r"data quality|validation|consistency|integrity", "data-quality", False),
    (r"data model|dimensional|fact|dimension|scd", "data-modelling", False),
    (r"orchestration|trigger|workflow|scheduling", "pipeline-orchestration", False),
    (r"performance tuning|query optimization|speed|latency", "performance-tuning", False),
    (r"ingestion|ingest", "data-ingestion", False),
    (r"etl|elt|transformation", "etl-elt", False),
    (r"ci/cd|devops|github", "cicd-devops", False),
    (r"legacy.*platform|teradata|oracle", "legacy-platforms", False),
]

BRIDGE_EXPLANATIONS: Dict[str, str] = {
    "metadata-management": "Unity Catalog governance on Gold tables (F-GENIE-002) and naming standards (F-DECOM-004).",
    "monitoring-observability": "Modular, observable pipeline architecture cutting debugging time (F-340B-003).",
    "secure-data-handling": "Access provisioning and offshore data-access compliance mapping (F-POCOS-003, F-POCOS-008, F-POCOS-009).",
    "relationship-management": "Cross-functional partnership with onshore technology teams, QA, governance leadership, and business stakeholders (F-POCOS-001, F-POCOS-005, F-POCOS-009).",
}

# Concepts in JD text that require explicit candidate confirmation (Q4 must stay absent unless confirmed)
UNCONFIRMED_CONCEPT_PATTERNS: List[Tuple[str, str]] = [
    (r"\bproduction support\b", "Production Support"),
    (r"\bon-call\b|\bpagerduty\b|\bincident\s+sla\b", "On-call / Incident SLAs"),
    (r"\boperational resilien\w*|\boperational reliab\w*", "Operational Resiliency"),
    (r"\bvendor management\b", "Vendor Management"),
    (r"\bprivacy\b|\bregulatory compliance\b|\bhipaa\b|\bphi\b|\bpii\b", "Privacy / Regulatory Claims"),
    (r"\bencryption\b|\bmasking\b|\brbac\b", "Encryption / Masking / RBAC"),
]


def _match_requirement(
    req: JDRequirement,
    is_must_have: bool,
    store: FactBankStore,
    embedding_fn: Optional[Callable[[str, List[str]], List[str]]] = None,
) -> CoverageItem:
    matched_fact_ids: List[str] = []
    bridge_notes: List[str] = []
    has_strong_skill = False
    has_bridge_only = False

    req_skills = list(dict.fromkeys([*req.canonical_skills, *sorted(store.find_skills_in_text(req.text))]))

    for skill_name in req_skills:
        ont = store.ontology_by_canonical.get(skill_name)
        if not ont or ont.status == "unevidenced":
            continue
        linked = store.skill_linked_fact_ids(skill_name)
        if ont.status == "evidenced" and linked:
            has_strong_skill = True
            for fid in linked:
                if fid not in matched_fact_ids:
                    matched_fact_ids.append(fid)
        elif ont.status == "bridge_only" and linked:
            has_bridge_only = True
            if ont.bridge_rule and ont.bridge_rule not in bridge_notes:
                bridge_notes.append(ont.bridge_rule)
            for fid in linked:
                if fid not in matched_fact_ids:
                    matched_fact_ids.append(fid)

    for pat, cap, is_bridge in CAPABILITY_PATTERNS:
        if re.search(pat, req.text, re.IGNORECASE):
            cap_facts = [f.id for f in store.facts if cap in f.capabilities]
            if cap_facts:
                for fid in cap_facts:
                    if fid not in matched_fact_ids:
                        matched_fact_ids.append(fid)
                if is_bridge:
                    has_bridge_only = True
                    note = BRIDGE_EXPLANATIONS.get(cap)
                    if note and note not in bridge_notes:
                        bridge_notes.append(note)
                else:
                    has_strong_skill = True

    unevidenced_in_req = [
        s for s in req_skills
        if s in store.ontology_by_canonical and store.ontology_by_canonical[s].status == "unevidenced"
    ]
    for s in req_skills:
        ont = store.ontology_by_canonical.get(s)
        if ont and ont.canonical == "REST APIs" and ont.status == "bridge_only":
            if s not in unevidenced_in_req:
                unevidenced_in_req.append(s)

    # Also detect unconfirmed concepts explicitly named in JD text (e.g. Operational Resiliency)
    for pat, label in UNCONFIRMED_CONCEPT_PATTERNS:
        if re.search(pat, req.text, re.IGNORECASE):
            if label not in unevidenced_in_req:
                # Only treat as unconfirmed if no candidate-confirmed fact mentions it
                confirmed = any(
                    f.proof_level == "stated_by_candidate" and re.search(pat, f.raw, re.IGNORECASE)
                    for f in store.facts
                )
                if not confirmed:
                    unevidenced_in_req.append(label)

    evidenced_in_req = [
        s for s in req_skills
        if s in store.ontology_by_canonical and store.ontology_by_canonical[s].status == "evidenced"
    ]

    if unevidenced_in_req and not evidenced_in_req and not has_strong_skill and not has_bridge_only:
        matched_fact_ids = []

    if not matched_fact_ids and embedding_fn is not None:
        tie_ids = embedding_fn(req.text, [f.id for f in store.facts])
        if tie_ids:
            matched_fact_ids.extend(tie_ids)
            has_bridge_only = True

    if has_strong_skill and not (unevidenced_in_req and len(evidenced_in_req) == 0):
        strength = "strong"
    elif matched_fact_ids and (has_bridge_only or evidenced_in_req):
        strength = "bridge"
    else:
        strength = "none"

    return CoverageItem(
        requirement_text=req.text,
        weight=req.weight,
        is_must_have=is_must_have,
        canonical_skills=req_skills,
        missing_skills=unevidenced_in_req,
        fact_ids=matched_fact_ids,
        strength=strength,
        bridge_notes=bridge_notes,
    )


def build_evidence_intake_questions(
    jd: JDProfile, coverage_items: List[CoverageItem], store: FactBankStore
) -> List[EvidenceIntakeQuestion]:
    """Generate targeted Evidence Intake questions for weak/missing must-haves and headline-only metrics."""
    questions: List[EvidenceIntakeQuestion] = []
    seen_qids = set()
    full_jd = " ".join([r.text for r in [*jd.must_have, *jd.nice_to_have]]).lower()

    if re.search(r"production support|monitoring|resilien|on-call|incident", full_jd):
        seen_qids.add("Q-PROD-SUPPORT")
        questions.append(
            EvidenceIntakeQuestion(
                question_id="Q-PROD-SUPPORT",
                requirement_text="Production support, monitoring, alerting & SLAs",
                question=(
                    "Did you handle production support or on-call for 340B / POCOS pipelines? "
                    "What tools/alerts did you monitor (Databricks job alerts, ADF monitor, Log Analytics), "
                    "and do you have any verified SLA or incident-resolution metrics?"
                ),
                suggested_role_id="optum_senior_de",
                suggested_project_id="340b_automation",
                suggested_skills=["Azure Databricks", "Production Support", "Monitoring & Observability"],
                suggested_capabilities=["production-support", "monitoring-observability", "operational-resiliency"],
            )
        )

    if re.search(r"secure data|privacy|security|governance|hipaa|banking|regulatory", full_jd):
        seen_qids.add("Q-SECURITY-CONTROLS")
        questions.append(
            EvidenceIntakeQuestion(
                question_id="Q-SECURITY-CONTROLS",
                requirement_text="Secure data handling, RBAC, masking & privacy controls",
                question=(
                    "Did you implement RBAC, column/row masking, encryption, or PHI/PII anonymization "
                    "in Unity Catalog, ADLS Gen2, or SQL reporting layers? Share concrete controls."
                ),
                suggested_role_id="optum_senior_de",
                suggested_project_id="340b_genie_agent",
                suggested_skills=["Unity Catalog", "Secure Data Handling", "Encryption & Masking"],
                suggested_capabilities=["secure-data-handling", "data-governance"],
            )
        )

    if re.search(r"streaming|kafka|api-based ingestion|rest api", full_jd):
        seen_qids.add("Q-STREAMING-API")
        questions.append(
            EvidenceIntakeQuestion(
                question_id="Q-STREAMING-API",
                requirement_text="Streaming data or production API-based ingestion",
                question=(
                    "Did you build any Spark Structured Streaming, Kafka, Event Hubs, or REST API ingestion "
                    "pipelines in a production Optum project (beyond your independent AI Health Analyser project)?"
                ),
                suggested_role_id="optum_senior_de",
                suggested_project_id="340b_automation",
                suggested_skills=["REST APIs", "Spark Structured Streaming"],
                suggested_capabilities=["data-ingestion", "api-integration"],
            )
        )

    if "Snowflake" in store.unevidenced_skill_names():
        seen_qids.add("Q-SNOWFLAKE")
        questions.append(
            EvidenceIntakeQuestion(
                question_id="Q-SNOWFLAKE",
                requirement_text="Snowflake hands-on evidence (currently excluded as unevidenced)",
                question=(
                    "Your old resume listed Snowflake in Skills with zero supporting bullets. "
                    "Where and how did you use Snowflake in production (tables, volumes, tasks)?"
                ),
                suggested_role_id="optum_de_analyst",
                suggested_project_id="pocos_reporting_migration",
                suggested_skills=["Snowflake"],
                suggested_capabilities=["data-warehousing", "etl-elt"],
            )
        )

    # Q3: Headline-only $5M savings & 70% speedup measurement backing story
    has_5m_exp = any(
        "$5M" in f.raw and f.project_id != "cross_role_impact"
        for f in store.facts
    )
    if not has_5m_exp:
        seen_qids.add("Q-COST-SAVINGS-5M")
        questions.append(
            EvidenceIntakeQuestion(
                question_id="Q-COST-SAVINGS-5M",
                requirement_text="Supporting Experience Fact for $5M Cost Savings & 70% Speedup (Q3)",
                question=(
                    "The $5M cost savings figure appears in Key Achievements without an Experience bullet backing it. "
                    "Which workloads/clusters/tables were tuned, how was $5M measured, and what was the exact before/after baseline for 70% faster 340B processing?"
                ),
                suggested_role_id="optum_senior_de",
                suggested_project_id="340b_automation",
                suggested_skills=["Azure Databricks", "Performance & Query Optimization"],
                suggested_capabilities=["cost-optimization", "performance-tuning"],
            )
        )

    for idx, item in enumerate(coverage_items):
        if item.is_must_have and item.strength == "none":
            qid = f"Q-GAP-{idx}"
            if qid not in seen_qids:
                seen_qids.add(qid)
                questions.append(
                    EvidenceIntakeQuestion(
                        question_id=qid,
                        requirement_text=item.requirement_text,
                        question=(
                            f"Do you have verified hands-on experience for: '{item.requirement_text}'? "
                            "Describe what you built, tools used, and measurable outcomes (or leave blank to keep excluded)."
                        ),
                        suggested_role_id="optum_senior_de",
                        suggested_project_id="340b_automation",
                        suggested_skills=[s for s in item.canonical_skills if s in store.ontology_by_canonical],
                        suggested_capabilities=[],
                    )
                )

    return questions


def map_jd_to_evidence(
    jd: JDProfile,
    store: FactBankStore,
    embedding_fn: Optional[Callable[[str, List[str]], List[str]]] = None,
) -> CoverageMap:
    """Stage B: deterministically map JD requirements to candidate fact IDs."""
    items: List[CoverageItem] = []
    for req in jd.must_have:
        items.append(_match_requirement(req, is_must_have=True, store=store, embedding_fn=embedding_fn))
    for req in jd.nice_to_have:
        items.append(_match_requirement(req, is_must_have=False, store=store, embedding_fn=embedding_fn))

    intake_questions = build_evidence_intake_questions(jd, items, store)
    return CoverageMap(items=items, intake_questions=intake_questions)
