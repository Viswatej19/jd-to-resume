"""Stage B: Deterministic Evidence Mapper linking JD requirements to verified fact IDs."""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple

from src.fact_bank import FactBankStore, _alias_pattern
from src.schemas import (
    CoverageItem,
    CoverageMap,
    EvidenceIntakeQuestion,
    JDProfile,
    JDRequirement,
)

# Deterministic theme/capability rules matching JD requirements to fact capabilities
CAPABILITY_PATTERNS: List[Tuple[str, str, bool]] = [
    # (regex_pattern, capability_key, is_bridge)
    (r"production support|production-grade|operational resilien|operational reliab", "production-support", True),
    (r"production-grade|production release", "production-grade", False),
    (r"monitoring|observab|troubleshooting|debug", "monitoring-observability", True),
    (r"operational resilien|operational reliab|slo", "operational-resiliency", True),
    (r"metadata management|data catalog|naming standard", "metadata-management", True),
    (r"secure data|data privacy|regulatory|compliance|access control|access provisioning", "secure-data-handling", True),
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
    "monitoring-observability": "Modular, observable pipeline architecture that reduced debugging/troubleshooting effort (F-340B-003, F-POCOS-008).",
    "production-support": "Production releases, Global Report deployment, and production 340B pipelines (F-POCOS-001, F-POCOS-005, F-340B-003).",
    "operational-resiliency": "Observable pipelines, embedded data quality validation, and SLO-governed decommissioning (F-340B-003, F-340B-006, F-DECOM-001).",
    "secure-data-handling": "Unity Catalog governance, controlled access provisioning, and offshore data-access compliance mapping (F-GENIE-002, F-POCOS-008, F-POCOS-009).",
    "relationship-management": "Cross-functional partnership with onshore technology teams, QA, governance leadership, and business stakeholders (F-POCOS-001, F-POCOS-005, F-POCOS-009).",
}

# Skills explicitly never evidenced unless added via Evidence Intake
HARD_UNAVAILABLE_LABELS = (
    "Kafka",
    "Spark Structured Streaming",
    "Autosys",
    "Informatica",
    "Netezza",
    "PL/SQL",
    "Auto Loader",
    "Delta Live Tables",
    "Terraform",
    "AWS",
    "GCP",
    "Airflow",
    "dbt",
    "Vendor Management",
    "On-call Rotation",
    "HIPAA / PHI",
    "Encryption & Masking",
    "Snowflake",
    "Pinecone",
)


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

    # 1. Check ontology skills attached to requirement or text
    req_skills = list(dict.fromkeys([*req.canonical_skills, *sorted(store.find_skills_in_text(req.text))]))

    for skill_name in req_skills:
        ont = store.ontology_by_canonical.get(skill_name)
        if not ont:
            continue
        if ont.status == "unevidenced":
            continue
        linked = store.skill_linked_fact_ids(skill_name)
        if ont.status == "evidenced" and linked:
            has_strong_skill = True
            for fid in linked:
                if fid not in matched_fact_ids:
                    matched_fact_ids.append(fid)
        elif ont.status == "bridge_only" and linked:
            has_bridge_only = True
            if ont.bridge_rule:
                bridge_notes.append(ont.bridge_rule)
            for fid in linked:
                if fid not in matched_fact_ids:
                    matched_fact_ids.append(fid)

    # 2. Check capability patterns across requirement text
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

    # 3. Check specific unevidenced entities in req_text so mixed lines still track missing tools
    unevidenced_in_req = [
        s for s in req_skills
        if s in store.ontology_by_canonical and store.ontology_by_canonical[s].status == "unevidenced"
    ]
    # Also flag REST APIs / API-based ingestion as missing in Optum production context if only in independent project
    for s in req_skills:
        ont = store.ontology_by_canonical.get(s)
        if ont and ont.canonical == "REST APIs" and ont.status == "bridge_only":
            if s not in unevidenced_in_req:
                unevidenced_in_req.append(s)

    evidenced_in_req = [
        s for s in req_skills
        if s in store.ontology_by_canonical and store.ontology_by_canonical[s].status == "evidenced"
    ]

    # Legacy platform check: Oracle/Teradata match strong, but Netezza/Informatica/PL-SQL do not
    if unevidenced_in_req and not evidenced_in_req and not has_strong_skill and not has_bridge_only:
        matched_fact_ids = []

    # 4. Optional embedding tie-breaker ONLY if deterministic matching found zero facts
    if not matched_fact_ids and embedding_fn is not None:
        tie_ids = embedding_fn(req.text, [f.id for f in store.facts])
        if tie_ids:
            matched_fact_ids.extend(tie_ids)
            has_bridge_only = True

    # Determine final strength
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
    """Generate targeted questions for weak/missing must-haves or common verification gaps."""
    questions: List[EvidenceIntakeQuestion] = []
    seen_qids = set()

    full_jd = " ".join([r.text for r in [*jd.must_have, *jd.nice_to_have]]).lower()

    # Production support / monitoring / SLAs
    if re.search(r"production support|monitoring|resilien|on-call|incident", full_jd):
        qid = "Q-PROD-SUPPORT"
        if qid not in seen_qids:
            seen_qids.add(qid)
            questions.append(
                EvidenceIntakeQuestion(
                    question_id=qid,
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

    # Security / masking / RBAC / PHI
    if re.search(r"secure data|privacy|security|governance|hipaa|banking|regulatory", full_jd):
        qid = "Q-SECURITY-CONTROLS"
        if qid not in seen_qids:
            seen_qids.add(qid)
            questions.append(
                EvidenceIntakeQuestion(
                    question_id=qid,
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

    # Streaming or API ingestion
    if re.search(r"streaming|kafka|api-based ingestion|rest api", full_jd):
        qid = "Q-STREAMING-API"
        if qid not in seen_qids:
            seen_qids.add(qid)
            questions.append(
                EvidenceIntakeQuestion(
                    question_id=qid,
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

    # Snowflake / metric derivation prompts for interview defense
    if "Snowflake" in store.unevidenced_skill_names():
        qid = "Q-SNOWFLAKE"
        seen_qids.add(qid)
        questions.append(
            EvidenceIntakeQuestion(
                question_id=qid,
                requirement_text="Snowflake hands-on evidence (currently hidden as unevidenced)",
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

    # Also add any uncovered must-have items not covered by the targeted buckets above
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
