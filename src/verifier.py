"""Stage E: Deterministic Verifier enforcing truth, ontology, facts, and style invariants."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from src.fact_bank import FactBankStore, NUMBER_TOKEN_RE
from src.schemas import (
    DraftResumeContent,
    VerificationReport,
    VerifierViolation,
    WrittenSentence,
)

FIRST_PERSON_RE = re.compile(r"\b(?:I|me|my|mine|we|our|ours|us)\b")
FILLER_RE = re.compile(
    r"\b(?:results-driven|passionate|hardworking|hard-working|dynamic|synergy|go-getter|responsible\s+for)\b",
    re.IGNORECASE,
)
YEARS_PHRASE_RE = re.compile(r"(\d+(?:\.\d+)?\+?\s*years?)", re.IGNORECASE)
BOLD_SPAN_RE = re.compile(r"\*\*[^*\n]+\*\*")

KEY_METRICS_CAPPED = ("70%", "$5M", "150+", "95%+", "15+", "100M+", "35")

BRIDGE_CAPABILITY_SUPPORT: Dict[str, Set[str]] = {
    "Metadata Management": {"metadata-management", "data-governance"},
    "Monitoring & Observability": {"monitoring-observability", "troubleshooting"},
    "Production Support": {"production-support", "production-grade", "operational-resiliency"},
    "Secure Data Handling": {"secure-data-handling", "data-governance"},
    "REST APIs": {"api-integration"},
}


def strip_markdown_bold(text: str) -> str:
    return text.replace("**", "").strip()


def _extract_allowed_numbers(fact_ids: List[str], store: FactBankStore) -> Set[str]:
    allowed: Set[str] = set()
    for fid in fact_ids:
        fact = store.facts_by_id.get(fid)
        if not fact:
            continue
        allowed.update(NUMBER_TOKEN_RE.findall(fact.raw))
        for m in fact.metrics:
            allowed.add(m.value)
    return allowed


def _check_years_phrases(
    text: str, location: str, allowed_phrases: Set[str], violations: List[VerifierViolation], fact_ids: List[str]
) -> None:
    for m in YEARS_PHRASE_RE.finditer(text):
        phrase = re.sub(r"\s+", " ", m.group(1)).strip().lower()
        # Allow duration phrases inside a fact if they match a fact metric? No, years of experience specifically
        if phrase not in allowed_phrases:
            violations.append(
                VerifierViolation(
                    rule="years_guard",
                    location=location,
                    message=f"Disallowed years phrase '{m.group(1)}'; allowed: {sorted(allowed_phrases)}",
                    severity="hard",
                    fact_ids=fact_ids,
                )
            )


def _check_sentence(
    sentence: WrittenSentence,
    location: str,
    is_bullet: bool,
    store: FactBankStore,
    allowed_years: Set[str],
    violations: List[VerifierViolation],
) -> None:
    plain = strip_markdown_bold(sentence.text)
    fids = sentence.source_fact_ids

    if not fids:
        violations.append(
            VerifierViolation(
                rule="traceability",
                location=location,
                message="Sentence has empty source_fact_ids.",
                severity="hard",
            )
        )
        return

    unknown_fids = [fid for fid in fids if fid not in store.facts_by_id]
    if unknown_fids:
        violations.append(
            VerifierViolation(
                rule="traceability",
                location=location,
                message=f"Unknown fact IDs cited: {unknown_fids}",
                severity="hard",
                fact_ids=fids,
            )
        )
        return

    # 1. Years guard
    _check_years_phrases(plain, location, allowed_years, violations, fids)

    # 2. Number guard (excluding allowed years phrases in summary)
    plain_for_nums = plain
    for yp in allowed_years:
        plain_for_nums = re.sub(re.escape(yp), " ", plain_for_nums, flags=re.IGNORECASE)
    # Strip known literal product suffixes only when the skill itself is backed by cited facts
    cited_skills: Set[str] = set()
    cited_caps: Set[str] = set()
    for fid in fids:
        fact = store.facts_by_id[fid]
        cited_skills.update(fact.skills)
        cited_caps.update(fact.capabilities)

    if "ADLS Gen2" in cited_skills:
        plain_for_nums = re.sub(r"\bADLS\s+Gen2\b", "ADLS_GEN_TOK", plain_for_nums, flags=re.IGNORECASE)
    if "Azure Data Factory" in cited_skills or "F-340B-001" in fids:
        plain_for_nums = re.sub(r"\b340B\b", "B_PROG_TOK", plain_for_nums, flags=re.IGNORECASE)

    allowed_nums = _extract_allowed_numbers(fids, store)
    for num in NUMBER_TOKEN_RE.findall(plain_for_nums):
        if num not in allowed_nums and not any(
            num == a or (len(num) >= 2 and num in a) for a in allowed_nums
        ):
            violations.append(
                VerifierViolation(
                    rule="number_guard",
                    location=location,
                    message=f"Unverified number/metric '{num}' not found in cited facts {fids}.",
                    severity="hard",
                    fact_ids=fids,
                )
            )

    # 3. Entity / Ontology guard
    found_skills = store.find_skills_in_text(plain)
    for skill_name in sorted(found_skills):
        ont = store.ontology_by_canonical[skill_name]
        if ont.status == "unevidenced":
            violations.append(
                VerifierViolation(
                    rule="entity_guard",
                    location=location,
                    message=f"Unevidenced skill '{skill_name}' is forbidden without Evidence Intake proof.",
                    severity="hard",
                    fact_ids=fids,
                )
            )
        elif ont.status == "bridge_only":
            needed_caps = BRIDGE_CAPABILITY_SUPPORT.get(skill_name, set())
            if skill_name not in cited_skills and not (needed_caps & cited_caps):
                violations.append(
                    VerifierViolation(
                        rule="entity_guard",
                        location=location,
                        message=(
                            f"Bridge '{skill_name}' used without supporting fact capability "
                            f"{sorted(needed_caps)} in {fids}."
                        ),
                        severity="hard",
                        fact_ids=fids,
                    )
                )
        else:
            # Evidenced skill must trace to at least one cited fact on this sentence
            if skill_name not in cited_skills:
                violations.append(
                    VerifierViolation(
                        rule="entity_guard",
                        location=location,
                        message=f"Skill '{skill_name}' is not linked to cited facts {fids}.",
                        severity="hard",
                        fact_ids=fids,
                    )
                )

    # 4. Style lints
    if FIRST_PERSON_RE.search(plain):
        violations.append(
            VerifierViolation(
                rule="style_first_person",
                location=location,
                message="First-person pronouns are not allowed.",
                severity="hard",
                fact_ids=fids,
            )
        )
    if FILLER_RE.search(plain):
        violations.append(
            VerifierViolation(
                rule="style_filler",
                location=location,
                message="Buzzword/filler phrasing detected.",
                severity="hard",
                fact_ids=fids,
            )
        )

    if is_bullet:
        bold_spans = BOLD_SPAN_RE.findall(sentence.text)
        if len(bold_spans) > 2:
            violations.append(
                VerifierViolation(
                    rule="style_bold_cap",
                    location=location,
                    message=f"Bullet has {len(bold_spans)} bold spans (max 2).",
                    severity="hard",
                    fact_ids=fids,
                )
            )
        if len(plain) > 205:
            violations.append(
                VerifierViolation(
                    rule="style_bullet_length",
                    location=location,
                    message=f"Bullet length ({len(plain)} chars) likely exceeds 2 rendered lines.",
                    severity="hard",
                    fact_ids=fids,
                )
            )


def verify_static_invariants(
    rendered_text: str,
    store: FactBankStore,
) -> List[VerifierViolation]:
    """Verify immutable employers, titles, dates, education, and all 4 certifications."""
    violations: List[VerifierViolation] = []
    prof = store.static_profile
    norm_text = re.sub(r"\s+", " ", rendered_text)

    required_invariants: List[Tuple[str, str]] = [
        ("full_name", prof["full_name"]),
        ("education", prof["education"][0]["degree"]),
        ("institution", prof["education"][0]["institution"]),
    ]
    for role in prof["experience_roles"]:
        required_invariants.append((f"role_{role['role_id']}_title", role["title"]))
        required_invariants.append((f"role_{role['role_id']}_dates", role["dates"]))
        required_invariants.append((f"role_{role['role_id']}_company", role["company"]))

    for cert in prof["certifications"]:
        required_invariants.append(("certification", cert))

    for label, expected in required_invariants:
        if label == "full_name":
            if expected.lower() not in norm_text.lower():
                violations.append(
                    VerifierViolation(
                        rule="immutable_guard",
                        location=label,
                        message=f"Immutable field missing or altered: '{expected}'",
                        severity="hard",
                    )
                )
        elif expected not in norm_text:
            violations.append(
                VerifierViolation(
                    rule="immutable_guard",
                    location=label,
                    message=f"Immutable field missing or altered: '{expected}'",
                    severity="hard",
                )
            )
    return violations


def verify_draft_resume(
    draft: DraftResumeContent,
    store: FactBankStore,
) -> VerificationReport:
    """Run all deterministic Stage E checks on DraftResumeContent."""
    violations: List[VerifierViolation] = []
    allowed_years = {
        p.lower().strip()
        for p in store.static_profile.get(
            "allowed_years_phrases", ["4.5 years", "4+ years", "over 4 years", "4.4 years"]
        )
    }

    # Check headline for unevidenced skills / disallowed years
    _check_years_phrases(draft.headline, "headline", allowed_years, violations, [])
    for sk in sorted(store.find_skills_in_text(draft.headline)):
        ont = store.ontology_by_canonical[sk]
        if ont.status == "unevidenced":
            violations.append(
                VerifierViolation(
                    rule="entity_guard",
                    location="headline",
                    message=f"Unevidenced skill '{sk}' is forbidden in headline.",
                    severity="hard",
                )
            )

    # Check skill rows strictly against evidenced_skills_with_facts()
    evidenced_map = store.evidenced_skills_with_facts()
    for row in draft.skill_rows:
        for sk in row.skills:
            if sk not in evidenced_map:
                violations.append(
                    VerifierViolation(
                        rule="skill_evidence_guard",
                        location=f"skills.{row.category_label}",
                        message=f"Skill '{sk}' lacks linked verified facts or is marked unevidenced.",
                        severity="hard",
                    )
                )

    all_sentences: List[Tuple[str, WrittenSentence, bool]] = []
    for i, s in enumerate(draft.summary_sentences):
        all_sentences.append((f"summary[{i}]", s, False))
    for i, s in enumerate(draft.achievements):
        all_sentences.append((f"achievements[{i}]", s, True))
    for role in draft.roles:
        for sp in role.subprojects:
            for i, b in enumerate(sp.bullets):
                all_sentences.append((f"experience.{role.role_id}.{sp.subproject_id}[{i}]", b, True))
    if draft.projects_compact_line is not None:
        all_sentences.append(("projects.compact", draft.projects_compact_line, True))
    for proj in draft.projects:
        for i, b in enumerate(proj.bullets):
            all_sentences.append((f"projects.{proj.project_id}[{i}]", b, True))

    # Per-sentence checks
    seen_texts: Dict[str, str] = {}
    metric_counts: Counter[str] = Counter()

    for loc, sent, is_bullet in all_sentences:
        _check_sentence(sent, loc, is_bullet, store, allowed_years, violations)

        plain_norm = re.sub(r"\s+", " ", strip_markdown_bold(sent.text)).lower()
        if plain_norm in seen_texts:
            violations.append(
                VerifierViolation(
                    rule="consistency_duplicate",
                    location=loc,
                    message=f"Duplicate sentence text also rendered at '{seen_texts[plain_norm]}'.",
                    severity="hard",
                    fact_ids=sent.source_fact_ids,
                )
            )
        else:
            seen_texts[plain_norm] = loc

        plain = strip_markdown_bold(sent.text)
        for metric in KEY_METRICS_CAPPED:
            if metric in plain:
                metric_counts[metric] += 1

    # Duplicate leading verbs within a subproject / achievement block
    verb_groups: List[Tuple[str, List[WrittenSentence]]] = [("achievements", draft.achievements)]
    for role in draft.roles:
        for sp in role.subprojects:
            verb_groups.append((f"{role.role_id}.{sp.subproject_id}", sp.bullets))
    for proj in draft.projects:
        verb_groups.append((f"projects.{proj.project_id}", proj.bullets))

    for g_name, items in verb_groups:
        seen_verbs: Dict[str, int] = {}
        for idx, b in enumerate(items):
            plain = strip_markdown_bold(b.text)
            m = re.match(r"^([A-Za-z]+)", plain)
            if not m:
                continue
            verb = m.group(1).lower()
            if verb in seen_verbs:
                violations.append(
                    VerifierViolation(
                        rule="style_duplicate_verb",
                        location=f"{g_name}[{idx}]",
                        message=f"Duplicate leading verb '{verb}' within {g_name} (first at index {seen_verbs[verb]}).",
                        severity="hard",
                        fact_ids=b.source_fact_ids,
                    )
                )
            else:
                seen_verbs[verb] = idx

    # Repeated metric cap (max 2 occurrences across resume)
    for metric, count in metric_counts.items():
        if count > 2:
            violations.append(
                VerifierViolation(
                    rule="style_metric_cap",
                    location="global",
                    message=f"Metric '{metric}' appears {count} times (max 2 allowed across resume).",
                    severity="hard",
                )
            )

    passed = not any(v.severity == "hard" for v in violations)
    return VerificationReport(passed=passed, violations=violations)
