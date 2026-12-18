"""Stage E: Deterministic Verifier + B1.3 Post-Render Integrity Gate + Q6 Verb Lint."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Set, Tuple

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
    "Secure Data Handling": {"secure-data-handling", "data-governance"},
    "REST APIs": {"api-integration"},
}

FORBIDDEN_RENDER_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("<built-in", re.compile(r"<built-in", re.IGNORECASE)),
    ("object at 0x", re.compile(r"object at 0x[0-9a-fA-F]+")),
    ("{{", re.compile(r"\{\{")),
    ("}}", re.compile(r"\}\}")),
    ("{%", re.compile(r"\{%")),
    ("%}", re.compile(r"%\}")),
    ("None", re.compile(r"\bNone\b")),
    ("undefined", re.compile(r"\bundefined\b")),
    ("[object", re.compile(r"\[object", re.IGNORECASE)),
    ("NaN", re.compile(r"\bNaN\b")),
]

KNOWN_SECTION_HEADINGS = {
    "PROFESSIONAL SUMMARY",
    "KEY ACHIEVEMENTS",
    "TECHNICAL SKILLS",
    "PROFESSIONAL EXPERIENCE",
    "PROJECTS",
    "EDUCATION",
    "CERTIFICATIONS",
}

# Q6: Verb changes that alter meaning when raw uses the anchor verb
VERB_SHIFT_PAIRS: List[Tuple[str, str]] = [
    ("resolving", "troubleshooting"),
    ("resolved", "troubleshot"),
    ("resolve", "troubleshoot"),
    ("led", "owned"),
    ("built", "designed"),
    ("designed", "built"),
    ("managed", "architected"),
]

ALLOWED_SUBPROJECT_ANCHORS: Dict[str, Tuple[str, ...]] = {
    "340b_automation": ("340b", "automation", "tps", "mvp", "pipeline", "engineering"),
    "340b_genie_agent": ("340b", "ce portal", "genie", "unity catalog", "curated data product"),
    "pocos_reporting_migration": ("enterprise reporting", "migration", "governance", "pocos"),
    "pocos_decommission_automation": ("decommission", "automation"),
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


def _check_verb_meaning_shifts(
    plain: str,
    location: str,
    fids: List[str],
    store: FactBankStore,
    violations: List[VerifierViolation],
) -> None:
    """Q6: Warn when a sentence switches verb meaning away from the cited fact's raw wording."""
    raw_combined = " ".join(
        store.facts_by_id[fid].raw.lower()
        for fid in fids
        if fid in store.facts_by_id
    )
    plain_lower = plain.lower()
    for orig_verb, shifted_verb in VERB_SHIFT_PAIRS:
        if (
            re.search(rf"\b{re.escape(orig_verb)}\b", raw_combined)
            and not re.search(rf"\b{re.escape(shifted_verb)}\b", raw_combined)
            and re.search(rf"\b{re.escape(shifted_verb)}\b", plain_lower)
        ):
            violations.append(
                VerifierViolation(
                    rule="verb_meaning_shift",
                    location=location,
                    message=(
                        f"Verb shifted from '{orig_verb}' in raw fact to '{shifted_verb}'. "
                        "Review whether original verb preserves truer meaning."
                    ),
                    severity="warning",
                    fact_ids=fids,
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

    _check_years_phrases(plain, location, allowed_years, violations, fids)

    plain_for_nums = plain
    for yp in allowed_years:
        plain_for_nums = re.sub(re.escape(yp), " ", plain_for_nums, flags=re.IGNORECASE)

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

    # Q6 warning lint for single-fact bullets whose verb drifted meaningfully
    if is_bullet and len(fids) == 1:
        _check_verb_meaning_shifts(plain, location, fids, store, violations)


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

    # Q5-compatible cert guard: all 4 credentials + Ongoing marker must appear (full or condensed)
    cert_tokens = ["DP-203", "AI-102", "PL-300", "IIT Madras", "Ongoing"]
    for tok in cert_tokens:
        if tok.lower() not in norm_text.lower():
            violations.append(
                VerifierViolation(
                    rule="immutable_guard",
                    location="certification",
                    message=f"Required certification marker missing: '{tok}'",
                    severity="hard",
                )
            )
    return violations


def verify_rendered_text_integrity(
    rendered_text: str,
    draft: DraftResumeContent,
    store: FactBankStore,
) -> List[VerifierViolation]:
    """B1.3 post-render integrity gate on extracted DOCX/PDF text."""
    violations: List[VerifierViolation] = []

    for label, pat in FORBIDDEN_RENDER_PATTERNS:
        if pat.search(rendered_text):
            violations.append(
                VerifierViolation(
                    rule="render_garbage_guard",
                    location="rendered_output",
                    message=f"Forbidden template/object artifact '{label}' detected in rendered text.",
                    severity="hard",
                )
            )

    # Empty section heading guard (heading followed immediately by another heading or EOF)
    non_empty_lines = [ln.strip() for ln in rendered_text.splitlines() if ln.strip()]
    for idx, ln in enumerate(non_empty_lines):
        if ln.upper() in KNOWN_SECTION_HEADINGS:
            if idx + 1 >= len(non_empty_lines) or non_empty_lines[idx + 1].upper() in KNOWN_SECTION_HEADINGS:
                violations.append(
                    VerifierViolation(
                        rule="empty_section_guard",
                        location=ln,
                        message=f"Section heading '{ln}' has no body content.",
                        severity="hard",
                    )
                )

    # Every Skills row must have >= 3 evidenced skills
    for row in draft.skill_rows:
        if len(row.skills) < 3:
            violations.append(
                VerifierViolation(
                    rule="skills_row_density",
                    location=f"skills.{row.category_label}",
                    message=f"Skill row '{row.category_label}' has only {len(row.skills)} skills (minimum 3 required).",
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

    # Subproject title truth check (Q2)
    for role in draft.roles:
        for sp in role.subprojects:
            if sp.title:
                for sk in sorted(store.find_skills_in_text(sp.title)):
                    if store.ontology_by_canonical[sk].status == "unevidenced":
                        violations.append(
                            VerifierViolation(
                                rule="subproject_title_guard",
                                location=f"experience.{role.role_id}.{sp.subproject_id}.title",
                                message=f"Unevidenced skill '{sk}' in subproject title '{sp.title}'.",
                                severity="hard",
                            )
                        )
                anchors = ALLOWED_SUBPROJECT_ANCHORS.get(sp.subproject_id, ())
                if anchors and not any(a in sp.title.lower() for a in anchors):
                    violations.append(
                        VerifierViolation(
                            rule="subproject_title_guard",
                            location=f"experience.{role.role_id}.{sp.subproject_id}.title",
                            message=f"Subproject title '{sp.title}' lost verified anchor {anchors}.",
                            severity="hard",
                        )
                    )

    evidenced_map = store.evidenced_skills_with_facts()
    for row in draft.skill_rows:
        if len(row.skills) < 3:
            violations.append(
                VerifierViolation(
                    rule="skills_row_density",
                    location=f"skills.{row.category_label}",
                    message=f"Skill row '{row.category_label}' has {len(row.skills)} skills (min 3).",
                    severity="hard",
                )
            )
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

    # Allow at most 2 bullets starting with the same verb in a sub-section (here enforce <= 1 duplicate, i.e. unique leading verbs per subproject)
    verb_groups: List[Tuple[str, List[WrittenSentence]]] = [("achievements", draft.achievements)]
    for role in draft.roles:
        for sp in role.subprojects:
            verb_groups.append((f"{role.role_id}.{sp.subproject_id}", sp.bullets))
    for proj in draft.projects:
        verb_groups.append((f"projects.{proj.project_id}", proj.bullets))

    for g_name, items in verb_groups:
        seen_verbs: Counter[str] = Counter()
        for idx, b in enumerate(items):
            plain = strip_markdown_bold(b.text)
            m = re.match(r"^([A-Za-z]+)", plain)
            if not m:
                continue
            verb = m.group(1).lower()
            seen_verbs[verb] += 1
            if seen_verbs[verb] > 2:
                violations.append(
                    VerifierViolation(
                        rule="style_duplicate_verb",
                        location=f"{g_name}[{idx}]",
                        message=f"Verb '{verb}' starts {seen_verbs[verb]} bullets in {g_name} (max 2).",
                        severity="hard",
                        fact_ids=b.source_fact_ids,
                    )
                )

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
