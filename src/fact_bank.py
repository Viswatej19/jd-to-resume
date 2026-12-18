"""Fact bank, skills ontology, and static profile loader, validator, and Evidence Intake manager."""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FACT_BANK_PATH = ROOT_DIR / "config" / "fact_bank.json"
DEFAULT_ONTOLOGY_PATH = ROOT_DIR / "config" / "skills_ontology.json"
DEFAULT_STATIC_PROFILE_PATH = ROOT_DIR / "config" / "static_profile.json"

NUMBER_TOKEN_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?\+?")


class FactMetric(BaseModel):
    value: str
    kind: str


class FactVariants(BaseModel):
    short: str
    medium: str
    long: str


class FactEntry(BaseModel):
    id: str
    role_id: str
    project_id: str
    raw: str
    skills: List[str] = Field(default_factory=list)
    capabilities: List[str] = Field(default_factory=list)
    metrics: List[FactMetric] = Field(default_factory=list)
    domains: List[str] = Field(default_factory=list)
    seniority_signal: str = "execution"
    proof_level: Literal["stated_by_candidate", "verified_by_document"] = "verified_by_document"
    variants: FactVariants


class SkillOntologyEntry(BaseModel):
    canonical: str
    aliases: List[str] = Field(default_factory=list)
    category: str
    status: Literal["evidenced", "bridge_only", "unevidenced"]
    bridge_rule: Optional[str] = None
    note: Optional[str] = None
    is_ai: bool = False


class FactBankStore:
    """In-memory view over fact_bank.json, skills_ontology.json, and static_profile.json."""

    def __init__(
        self,
        facts: List[FactEntry],
        ontology: List[SkillOntologyEntry],
        static_profile: Dict[str, Any],
        fact_bank_path: Path = DEFAULT_FACT_BANK_PATH,
        ontology_path: Path = DEFAULT_ONTOLOGY_PATH,
        static_profile_path: Path = DEFAULT_STATIC_PROFILE_PATH,
    ) -> None:
        self.facts = facts
        self.facts_by_id: Dict[str, FactEntry] = {f.id: f for f in facts}
        self.ontology = ontology
        self.ontology_by_canonical: Dict[str, SkillOntologyEntry] = {
            s.canonical: s for s in ontology
        }
        self.static_profile = static_profile
        self.fact_bank_path = fact_bank_path
        self.ontology_path = ontology_path
        self.static_profile_path = static_profile_path

    @classmethod
    def load(
        cls,
        fact_bank_path: Path = DEFAULT_FACT_BANK_PATH,
        ontology_path: Path = DEFAULT_ONTOLOGY_PATH,
        static_profile_path: Path = DEFAULT_STATIC_PROFILE_PATH,
    ) -> "FactBankStore":
        fb_raw = json.loads(Path(fact_bank_path).read_text(encoding="utf-8"))
        ont_raw = json.loads(Path(ontology_path).read_text(encoding="utf-8"))
        prof_raw = json.loads(Path(static_profile_path).read_text(encoding="utf-8"))
        facts = [FactEntry(**f) for f in fb_raw.get("facts", [])]
        ontology = [SkillOntologyEntry(**s) for s in ont_raw.get("skills", [])]
        return cls(
            facts=facts,
            ontology=ontology,
            static_profile=prof_raw,
            fact_bank_path=Path(fact_bank_path),
            ontology_path=Path(ontology_path),
            static_profile_path=Path(static_profile_path),
        )

    def save_facts(self) -> None:
        payload = {
            "version": "2.0",
            "facts": [f.model_dump() for f in self.facts],
        }
        self.fact_bank_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def save_ontology(self) -> None:
        payload = {
            "version": "2.0",
            "skills": [s.model_dump(exclude_none=True) for s in self.ontology],
        }
        self.ontology_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def save_static_profile(self) -> None:
        self.static_profile_path.write_text(
            json.dumps(self.static_profile, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def add_candidate_evidence_fact(
        self,
        *,
        role_id: str,
        project_id: str,
        raw: str,
        skills: List[str],
        capabilities: List[str],
        metrics: Optional[List[FactMetric]] = None,
        domains: Optional[List[str]] = None,
    ) -> FactEntry:
        """Persist a new stated_by_candidate fact from Evidence Intake and upgrade ontology skills."""
        clean_raw = re.sub(r"\s+", " ", raw).strip()
        if not clean_raw:
            raise ValueError("Evidence statement cannot be empty.")

        prefix = "F-INTAKE"
        existing_nums = [
            int(m.group(1))
            for f in self.facts
            for m in [re.match(r"^F-INTAKE-(\d+)$", f.id)]
            if m
        ]
        next_idx = (max(existing_nums) + 1) if existing_nums else 1
        fact_id = f"{prefix}-{next_idx:03d}"

        metric_objs = metrics or [
            FactMetric(value=tok, kind="candidate_metric")
            for tok in NUMBER_TOKEN_RE.findall(clean_raw)
        ]

        entry = FactEntry(
            id=fact_id,
            role_id=role_id,
            project_id=project_id,
            raw=clean_raw,
            skills=skills,
            capabilities=capabilities,
            metrics=metric_objs,
            domains=domains or ["healthcare"],
            seniority_signal="ownership",
            proof_level="stated_by_candidate",
            variants=FactVariants(
                short=clean_raw[:110].rstrip(" ,;.") + ("." if not clean_raw[:110].endswith(".") else ""),
                medium=clean_raw,
                long=clean_raw,
            ),
        )
        self.facts.append(entry)
        self.facts_by_id[entry.id] = entry

        for skill_name in skills:
            if skill_name in self.ontology_by_canonical:
                self.ontology_by_canonical[skill_name].status = "evidenced"
            else:
                new_ont = SkillOntologyEntry(
                    canonical=skill_name,
                    aliases=[skill_name],
                    category="Data Engineering & Cloud",
                    status="evidenced",
                )
                self.ontology.append(new_ont)
                self.ontology_by_canonical[skill_name] = new_ont

        self.save_facts()
        self.save_ontology()
        return entry

    def skill_linked_fact_ids(self, canonical_skill: str) -> List[str]:
        """Return all fact IDs that list this canonical skill."""
        return [f.id for f in self.facts if canonical_skill in f.skills]

    def evidenced_skills_with_facts(self) -> Dict[str, List[str]]:
        """Return mapping of canonical evidenced skills -> non-empty fact ID lists."""
        result: Dict[str, List[str]] = {}
        for s in self.ontology:
            if s.status != "evidenced":
                continue
            linked = self.skill_linked_fact_ids(s.canonical)
            if linked:
                result[s.canonical] = linked
        return result

    def unevidenced_skill_names(self) -> List[str]:
        """Return canonical skills marked unevidenced or lacking any linked fact."""
        out: List[str] = []
        for s in self.ontology:
            linked = self.skill_linked_fact_ids(s.canonical)
            if s.status == "unevidenced" or (s.status == "evidenced" and not linked):
                out.append(s.canonical)
        return out

    def find_skills_in_text(self, text: str) -> Set[str]:
        """Return canonical skill names matching longest-first so compound names (e.g. Spark SQL) don't double-trigger shorter ones."""
        found: Set[str] = set()
        alias_pairs: List[Tuple[str, str]] = []
        for s in self.ontology:
            for cand in (s.canonical, *s.aliases):
                alias_pairs.append((cand, s.canonical))
        alias_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)

        masked = text
        for cand, canonical in alias_pairs:
            pat = _alias_pattern(cand)
            if pat.search(masked):
                found.add(canonical)
                masked = pat.sub(" " * len(cand), masked)
        return found

    def computed_experience_years(self, reference_date: Optional[date] = None) -> float:
        """Compute exact years from experience_start_ym rounded down to nearest 0.1."""
        start_ym = self.static_profile.get("experience_start_ym", "2022-07")
        year_s, month_s = start_ym.split("-")
        start_y, start_m = int(year_s), int(month_s)
        today = reference_date or date.today()
        months = (today.year - start_y) * 12 + (today.month - start_m)
        return round(max(0.0, months / 12.0), 1)

    def has_valid_profile_links(self) -> Tuple[bool, List[str]]:
        """Check whether LinkedIn and GitHub URLs contain real profile paths."""
        contact = self.static_profile.get("contact", {})
        missing: List[str] = []
        li = str(contact.get("linkedin_url", "")).strip()
        gh = str(contact.get("github_url", "")).strip()
        if not re.match(r"^https?://(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?$", li):
            missing.append("linkedin_url")
        if not re.match(r"^https?://(?:www\.)?github\.com/[A-Za-z0-9_.-]+/?$", gh):
            missing.append("github_url")
        return len(missing) == 0, missing


def _alias_pattern(alias: str) -> re.Pattern[str]:
    """Build case-insensitive boundary-aware regex for a skill token/alias."""
    escaped = re.escape(alias.strip())
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


def validate_fact_bank_integrity(store: FactBankStore) -> List[str]:
    """Validate fact bank rules: no orphan numbers and every skill traces to raw or ontology."""
    errors: List[str] = []
    for fact in store.facts:
        raw_nums = set(NUMBER_TOKEN_RE.findall(fact.raw))
        metric_vals = {m.value for m in fact.metrics}
        # Every declared metric must appear in raw (exact or substring like '90' in '~90')
        for mv in metric_vals:
            if mv not in fact.raw:
                errors.append(f"{fact.id}: metric '{mv}' missing from raw text")

        # Check numbers across variants: every number token in a variant must appear in raw or metrics
        allowed_nums = raw_nums | metric_vals
        for v_name, v_text in fact.variants.model_dump().items():
            for num in NUMBER_TOKEN_RE.findall(v_text):
                if num not in allowed_nums and not any(num in a or a in num for a in allowed_nums):
                    errors.append(
                        f"{fact.id} ({v_name}): orphan number '{num}' not in raw/metrics {sorted(allowed_nums)}"
                    )

        # Every attached skill must exist in ontology and either appear in raw (via aliases) or be candidate-stated
        for skill in fact.skills:
            if skill not in store.ontology_by_canonical:
                errors.append(f"{fact.id}: skill '{skill}' missing from skills_ontology.json")
                continue
            if fact.proof_level == "verified_by_document":
                ont = store.ontology_by_canonical[skill]
                candidates = [ont.canonical, *ont.aliases]
                if not any(_alias_pattern(c).search(fact.raw) for c in candidates):
                    errors.append(
                        f"{fact.id}: skill '{skill}' does not trace to raw text '{fact.raw}'"
                    )
    return errors
