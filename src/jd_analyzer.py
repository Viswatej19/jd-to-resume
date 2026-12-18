"""Stage A: Job Description Analyzer with disk/memory SHA-256 caching and deterministic normalization."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from src.fact_bank import FactBankStore, _alias_pattern
from src.llm_client import call_structured_openai
from src.schemas import JDProfile, JDRequirement, LLMStageLog

logger = logging.getLogger(__name__)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "jd_profiles"

JD_ANALYZER_SYSTEM_PROMPT = """You are a senior technical recruiter analyzing a Job Description (JD).
Extract structured hiring signals from the JD ONLY—never invent requirements not present in the JD.
Rules:
- must_have: core required skills/responsibilities (weight = 3).
- nice_to_have: preferred/good-to-have items (weight = 1).
- ats_phrases: exact recruiter/ATS search strings from the JD (1 to 4 words each, e.g. "Databricks", "PySpark", "Azure Data Factory", "ADLS", "ETL/ELT", "data lakehouse", "data quality controls", "metadata management", "secure data handling", "production support", "monitoring", "troubleshooting", "performance tuning", "operational resiliency").
- min_years: numeric minimum years if stated (e.g. 5.0 for "5+ years"), else null.
- mentions_azure_cert: true only if JD mentions Azure or Microsoft data certifications.
- is_ai_heavy: true only if the role's primary focus is GenAI, LLMs, RAG, or Agentic AI (false for pure/core Data Engineering roles)."""


def clean_job_description(jd_text: str) -> str:
    """Normalize whitespace and invisible Unicode chars in pasted JD text."""
    text = jd_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def compute_jd_hash(cleaned_jd: str) -> str:
    """Deterministic SHA-256 cache key for a cleaned JD."""
    return hashlib.sha256(cleaned_jd.encode("utf-8")).hexdigest()[:16]


def _extract_min_years(text: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs)", text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def _detect_is_ai_heavy(text: str) -> bool:
    ai_hits = len(
        re.findall(
            r"\b(?:agentic\s+ai|gen\s*ai|generative\s+ai|llm|large\s+language\s+model|rag|langchain|langgraph|prompt\s+engineering|embeddings|mcp|vector\s+database)\b",
            text,
            re.IGNORECASE,
        )
    )
    de_hits = len(
        re.findall(
            r"\b(?:databricks|pyspark|spark|azure\s+data\s+factory|adf|adls|etl|elt|lakehouse|medallion|delta\s+lake|production\s+support|operational\s+resiliency)\b",
            text,
            re.IGNORECASE,
        )
    )
    return ai_hits >= 3 and ai_hits >= de_hits


def _post_normalize_profile(
    profile: JDProfile, cleaned_jd: str, store: FactBankStore
) -> JDProfile:
    """Enrich canonical skills using ontology aliases and enforce deterministic flags."""
    if profile.min_years is None:
        profile.min_years = _extract_min_years(cleaned_jd)
    if re.search(r"(?:dp-?203|ai-?102|azure.*certif|microsoft\s+certified)", cleaned_jd, re.I):
        profile.mentions_azure_cert = True
    # Only consider AI-heavy if JD genuinely centers on AI/LLM/Agentic work
    if not _detect_is_ai_heavy(cleaned_jd):
        profile.is_ai_heavy = False

    for req in [*profile.must_have, *profile.nice_to_have]:
        matched = sorted(store.find_skills_in_text(req.text))
        existing = list(dict.fromkeys([*req.canonical_skills, *matched]))
        req.canonical_skills = existing
        req.weight = 3 if req in profile.must_have else 1

    # Ensure key ontology skills appearing in JD are in ats_phrases if missed
    seen_lower = {p.lower() for p in profile.ats_phrases}
    for s in store.ontology:
        for cand in (s.canonical, *s.aliases):
            if _alias_pattern(cand).search(cleaned_jd) and cand.lower() not in seen_lower:
                # Prefer canonical/short JD-present term
                if len(cand) <= 30:
                    profile.ats_phrases.append(cand)
                    seen_lower.add(cand.lower())
                break

    return profile


def analyze_jd_heuristic(jd_text: str, store: FactBankStore) -> JDProfile:
    """Deterministic JD parser used for offline tests or heuristic validation."""
    cleaned = clean_job_description(jd_text)
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    first_line = lines[0] if lines else "Data Engineer"
    company = "Target Company"
    role_title = first_line
    for sep in ("—", "-", "|", "–"):
        if sep in first_line:
            parts = [p.strip() for p in first_line.split(sep, 1)]
            if parts[0] and parts[1]:
                company, role_title = parts[0], parts[1]
                break

    must_have: List[JDRequirement] = []
    nice_to_have: List[JDRequirement] = []
    in_nice = False

    for ln in lines[1:]:
        lower = ln.lower()
        if any(marker in lower for marker in ("good to have", "nice to have", "preferred", "asset")):
            in_nice = True
            if len(ln) < 25:
                continue
        if lower.startswith("experience:") and _extract_min_years(ln):
            continue
        req_skills = sorted(store.find_skills_in_text(ln))
        req = JDRequirement(
            text=ln.lstrip("-•* "),
            canonical_skills=req_skills,
            weight=1 if in_nice else 3,
            category="preferred" if in_nice else "core",
        )
        if in_nice:
            nice_to_have.append(req)
        else:
            must_have.append(req)

    ats_phrases: List[str] = []
    phrase_candidates = [
        "Databricks",
        "PySpark",
        "Spark SQL",
        "SQL",
        "Azure Data Factory",
        "ADLS",
        "ETL/ELT",
        "data lakehouse",
        "data modelling",
        "data quality",
        "metadata management",
        "secure data handling",
        "production support",
        "monitoring",
        "troubleshooting",
        "performance tuning",
        "operational resiliency",
        "data governance",
        "Delta Lake",
        "medallion architecture",
        "pipeline orchestration",
        "CI/CD",
        "GitHub",
        "Agentic AI",
        "RAG",
        "LLM",
        "Unity Catalog",
    ]
    for p in phrase_candidates:
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(p)}(?![A-Za-z0-9_])", cleaned, re.I):
            ats_phrases.append(p)

    min_years = _extract_min_years(cleaned)
    red_flags = [f"{min_years:g}+ years experience stated in JD"] if min_years else []
    is_ai = _detect_is_ai_heavy(cleaned)
    domain = "banking/financial services" if re.search(r"\b(bank|cibc|financial)\b", cleaned, re.I) else "enterprise"

    themes = []
    theme_map = [
        ("production-support", r"production support|operational resilien"),
        ("monitoring-observability", r"monitoring|troubleshooting|observab"),
        ("data-quality", r"data quality|validation"),
        ("metadata-management", r"metadata|catalog|governance"),
        ("secure-data-handling", r"secure data|compliance|access"),
        ("performance-tuning", r"performance tuning|optimization"),
        ("relationship-management", r"relationships|stakeholder|partners|communication"),
        ("lakehouse", r"lakehouse|medallion|delta lake"),
    ]
    for t_name, pat in theme_map:
        if re.search(pat, cleaned, re.I):
            themes.append(t_name)

    profile = JDProfile(
        role_title=role_title,
        company=company,
        seniority="Senior" if "senior" in role_title.lower() or (min_years and min_years >= 5) else "Mid-Senior",
        min_years=min_years,
        domain=domain,
        must_have=must_have,
        nice_to_have=nice_to_have,
        responsibility_themes=themes,
        soft_skill_themes=["Stakeholder Management", "Communication"] if "communication" in cleaned.lower() else [],
        ats_phrases=ats_phrases,
        red_flags=red_flags,
        mentions_azure_cert=bool(re.search(r"dp-?203|ai-?102|azure.*certif", cleaned, re.I)),
        is_ai_heavy=is_ai,
    )
    return _post_normalize_profile(profile, cleaned, store)


def analyze_jd(
    jd_text: str,
    store: FactBankStore,
    *,
    api_key: Optional[str] = None,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    use_responses_api: Optional[bool] = None,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    client: Optional[OpenAI] = None,
) -> Tuple[JDProfile, Optional[LLMStageLog]]:
    """Analyze a Job Description using OpenAI (cached by JD hash) or deterministic heuristic if offline."""
    cleaned = clean_job_description(jd_text)
    if len(cleaned) < 40:
        raise ValueError("Job Description must be at least 40 characters.")

    jhash = compute_jd_hash(cleaned)
    cache_file = (cache_dir / f"{jhash}.json") if cache_dir is not None else None
    if cache_file and cache_file.is_file():
        cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
        profile = _post_normalize_profile(JDProfile(**cached_data), cleaned, store)
        logger.info("Stage A JD Analyzer cache hit hash=%s role=%s", jhash, profile.role_title)
        return profile, None

    if not api_key and client is None:
        profile = analyze_jd_heuristic(cleaned, store)
        logger.info("Stage A JD Analyzer heuristic hash=%s role=%s", jhash, profile.role_title)
        return profile, None

    ontology_names = [s.canonical for s in store.ontology]
    user_prompt = (
        f"CANONICAL ONTOLOGY SKILLS:\n{', '.join(ontology_names)}\n\n"
        f"JOB DESCRIPTION:\n{cleaned}"
    )

    profile, log = call_structured_openai(
        stage="stage_a_jd_analyzer",
        response_model=JDProfile,
        system_prompt=JD_ANALYZER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        api_key=api_key or "",
        model=model,
        base_url=base_url,
        use_responses_api=use_responses_api,
        temperature=0.0,
        client=client,
    )
    profile = _post_normalize_profile(profile, cleaned, store)

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Stage A JD Analyzer complete hash=%s must=%d nice=%d phrases=%d",
        jhash,
        len(profile.must_have),
        len(profile.nice_to_have),
        len(profile.ats_phrases),
    )
    return profile, log
