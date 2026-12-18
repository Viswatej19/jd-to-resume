"""OpenAI resume tailoring engine with strict 3-tier anti-hallucination grounding."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from src.schemas import (
    DiffEntry,
    TailoredResumeOutput,
    TokenUsageInfo,
)

DEFAULT_CONTENT_PATH = Path(__file__).resolve().parent.parent / "config" / "master_mutable_content.json"

# Approximate USD pricing per 1M tokens for cost estimation in the Usage tab.
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "o4-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
}

SYSTEM_PROMPT = """You are an elite ATS Resume Tailoring Engine. Your ONLY task is to tailor the candidate's mutable resume content to the provided Job Description (JD) and return valid structured JSON matching the output schema.

MANDATORY RULES:
1. ZERO CONVERSATION / ZERO QUESTIONS: Never ask clarifying questions, output disclaimers, or add commentary outside the JSON schema. Always produce the complete tailored resume immediately.

2. 3-TIER KEYWORD GROUNDING POLICY (STRICT ANTI-HALLUCINATION):
   - Tier 1 — Direct Evidence (Include & Emphasize): Skills, tools, cloud services, architectures, and domains explicitly present in the master resume that match the JD. Mirror the JD's exact ATS phrasing and acronyms.
   - Tier 2 — Close Semantic Equivalence (Bridge Truthfully): When the JD uses a standard category name, synonym, or architectural description that directly matches a tool/responsibility in the master resume, align the phrasing truthfully alongside the real tool (e.g., Databricks -> "unified analytics platform (Databricks)"; ADF/PySpark -> "cloud ETL/ELT orchestration"). Record each bridge in `ats_report.bridged_tier2_keywords`.
   - Tier 3 — Unrelated or Unevidenced Skills (STRICTLY FORBIDDEN): NEVER add any skill, language, methodology, tool, cloud service, certification, or domain NOT supported by the master resume (e.g., DSA / Data Structures & Algorithms, AWS/GCP services not present, Kafka, Terraform, Kubernetes, etc. if absent). Completely exclude them from every resume section and log them in `ats_report.excluded_tier3_keywords` with a concise 1-line reason.

3. ABSOLUTE FACTS LOCK:
   - Never invent metrics, percentages, scale numbers, job titles, employers, tools, certifications, or projects.
   - Preserve or truthfully reframe only facts and metrics already in the master resume (e.g., 150+ daily active users, 70% faster, $5M cost savings, ~90 min to <25 sec / 95%+, 15+ person-hours, 100M+ records, 35 enterprise applications, 6 reports, 4.5 years, Jan 2026 promotion).

4. STRICT 2-PAGE LAYOUT & CHARACTER-COUNT LOCK:
   - Preserve the exact number of roles, bullets per slot, and skill rows defined in the schema.
   - For `professional_summary`: keep length strictly within +/-5% of its `target_chars` (plain text).
   - For every item in `key_achievements`, `technical_skills`, `experience`, and `projects`: keep length strictly within +/-8% of its `target_chars` (measured on plain text WITHOUT `**` markers).

5. 10/10 ATS OPTIMIZATION & VISUAL FORMATTING:
   - Front-load high-priority Tier 1 & Tier 2 JD keywords naturally into `professional_summary`, `technical_skills`, `key_achievements`, and top experience bullets.
   - Use strong action verbs, impact-first phrasing, and clean ATS-safe standard characters (no exotic symbols or keyword stuffing).
   - `professional_summary` and `technical_skills` values must be plain text (NO `**` markers).
   - For `key_achievements`, `experience`, and `projects` bullets, you may wrap 1 to 3 key matching technologies or metrics per bullet in `**double asterisks**` (e.g., `**Databricks**`, `**70% faster**`) to match the master resume's emphasis."""


def load_master_mutable_content(path: Path = DEFAULT_CONTENT_PATH) -> Dict[str, Any]:
    """Load the immutable master mutable-content baseline JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean_job_description(jd_text: str) -> str:
    """Normalize pasted Job Description text to reduce token bloat while keeping all content."""
    text = jd_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def build_compact_master_payload(master_data: Dict[str, Any]) -> Dict[str, Any]:
    """Build a minimal-token JSON payload containing only mutable text and char targets."""
    exp_map = {
        ("optum_senior_de", "340b_automation"): "optum_senior_de_340b_automation",
        ("optum_senior_de", "340b_genie_agent"): "optum_senior_de_340b_genie_agent",
        ("optum_de_analyst", "pocos_reporting_migration"): "optum_de_analyst_pocos_reporting",
        ("optum_de_analyst", "pocos_decommission_automation"): "optum_de_analyst_pocos_decommission",
    }

    experience_payload: Dict[str, List[Dict[str, Any]]] = {}
    for role in master_data["experience"]:
        for sp in role["subprojects"]:
            slot_key = exp_map[(role["role_id"], sp["subproject_id"])]
            experience_payload[slot_key] = [
                {
                    "slot": f"b{b['index']}",
                    "text": b["text"],
                    "target_chars": b["char_count"],
                }
                for b in sp["bullets"]
            ]

    projects_payload: Dict[str, List[Dict[str, Any]]] = {}
    for proj in master_data["projects"]:
        projects_payload[proj["project_id"]] = [
            {
                "slot": f"b{b['index']}",
                "text": b["text"],
                "target_chars": b["char_count"],
            }
            for b in proj["bullets"]
        ]

    return {
        "professional_summary": {
            "text": master_data["professional_summary"]["text"],
            "target_chars": master_data["professional_summary"]["char_count"],
        },
        "key_achievements": [
            {
                "slot": f"b{b['index']}",
                "text": b["text"],
                "target_chars": b["char_count"],
            }
            for b in master_data["key_achievements"]
        ],
        "technical_skills": {
            key: {"text": val["text"], "target_chars": val["char_count"]}
            for key, val in master_data["technical_skills"].items()
        },
        "experience": experience_payload,
        "projects": projects_payload,
    }


def strip_bold_markers(text: str) -> str:
    """Strip markdown bold markers (**) and collapse stray single/extra newlines."""
    cleaned = re.sub(r"\s*\n+\s*", " ", text).strip()
    return cleaned.replace("**", "")


def normalize_bullet_markdown(text: str) -> str:
    """Keep valid paired **bold** spans and strip any unmatched ** or newlines."""
    single_line = re.sub(r"\s*\n+\s*", " ", text).strip()
    # Preserve paired **...**, remove any stray unclosed **
    parts = re.split(r"(\*\*[^*\n]+\*\*)", single_line)
    out: List[str] = []
    for part in parts:
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            out.append(part)
        else:
            out.append(part.replace("**", ""))
    return "".join(out)


def _sanitize_output(output: TailoredResumeOutput) -> TailoredResumeOutput:
    """Sanitize generated fields and clamp score bounds."""
    output.professional_summary = strip_bold_markers(output.professional_summary)

    for field_name in output.technical_skills.model_fields:
        val = getattr(output.technical_skills, field_name)
        setattr(output.technical_skills, field_name, strip_bold_markers(val))

    for slot_group in (
        output.key_achievements,
        output.experience.optum_senior_de_340b_automation,
        output.experience.optum_senior_de_340b_genie_agent,
        output.experience.optum_de_analyst_pocos_reporting,
        output.experience.optum_de_analyst_pocos_decommission,
        output.projects.ai_health_analyser,
        output.projects.youtube_content_automation,
    ):
        for field_name in slot_group.model_fields:
            val = getattr(slot_group, field_name)
            setattr(slot_group, field_name, normalize_bullet_markdown(val))

    output.ats_report.estimated_ats_score = max(
        0, min(100, int(output.ats_report.estimated_ats_score))
    )
    return output


def estimate_api_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for the given OpenAI model and token counts."""
    normalized = model.strip().lower()
    pricing = MODEL_PRICING_PER_1M.get(normalized)
    if pricing is None:
        for prefix, rates in MODEL_PRICING_PER_1M.items():
            if normalized.startswith(prefix):
                pricing = rates
                break
    if pricing is None:
        pricing = (2.00, 8.00)
    in_rate, out_rate = pricing
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000, 6)


def _make_diff_entry(
    section: str,
    slot_label: str,
    original_text: str,
    tailored_raw: str,
    max_pct_deviation: float,
) -> DiffEntry:
    tailored_plain = strip_bold_markers(tailored_raw)
    orig_len = max(1, len(original_text))
    tail_len = len(tailored_plain)
    delta_pct = round(((tail_len - orig_len) / orig_len) * 100.0, 1)
    return DiffEntry(
        section=section,
        slot_label=slot_label,
        original_text=original_text,
        tailored_text=tailored_plain,
        original_chars=len(original_text),
        tailored_chars=tail_len,
        delta_pct=delta_pct,
        within_limit=abs(delta_pct) <= max_pct_deviation,
    )


def build_diff_entries(
    master_data: Dict[str, Any], tailored: TailoredResumeOutput
) -> List[DiffEntry]:
    """Build an auditable side-by-side diff across every mutable slot."""
    diffs: List[DiffEntry] = [
        _make_diff_entry(
            "Professional Summary",
            "Summary",
            master_data["professional_summary"]["text"],
            tailored.professional_summary,
            5.0,
        )
    ]

    for b_orig, b_tail in zip(
        master_data["key_achievements"], tailored.key_achievements.as_list()
    ):
        diffs.append(
            _make_diff_entry(
                "Key Achievements",
                f"Achievement #{b_orig['index'] + 1}",
                b_orig["text"],
                b_tail,
                8.0,
            )
        )

    tailored_skills = tailored.technical_skills.as_dict()
    for key, meta in master_data["technical_skills"].items():
        diffs.append(
            _make_diff_entry(
                "Technical Skills",
                meta["label"],
                meta["text"],
                tailored_skills[key],
                8.0,
            )
        )

    exp_slots = {
        ("optum_senior_de", "340b_automation"): (
            "Senior Data Engineering Analyst | 340B Automation",
            tailored.experience.optum_senior_de_340b_automation.as_list(),
        ),
        ("optum_senior_de", "340b_genie_agent"): (
            "Senior Data Engineering Analyst | 340B Genie Agent",
            tailored.experience.optum_senior_de_340b_genie_agent.as_list(),
        ),
        ("optum_de_analyst", "pocos_reporting_migration"): (
            "Data Engineering Analyst | POCOS Reporting & Migration",
            tailored.experience.optum_de_analyst_pocos_reporting.as_list(),
        ),
        ("optum_de_analyst", "pocos_decommission_automation"): (
            "Data Engineering Analyst | POCOS Decommission & Automation",
            tailored.experience.optum_de_analyst_pocos_decommission.as_list(),
        ),
    }

    for role in master_data["experience"]:
        for sp in role["subprojects"]:
            section_name, tail_bullets = exp_slots[(role["role_id"], sp["subproject_id"])]
            for b_orig, b_tail in zip(sp["bullets"], tail_bullets):
                diffs.append(
                    _make_diff_entry(
                        section_name,
                        f"Bullet #{b_orig['index'] + 1}",
                        b_orig["text"],
                        b_tail,
                        8.0,
                    )
                )

    proj_slots = {
        "ai_health_analyser": (
            "Project | AI Health Analyser",
            tailored.projects.ai_health_analyser.as_list(),
        ),
        "youtube_content_automation": (
            "Project | YouTube Content Automation",
            tailored.projects.youtube_content_automation.as_list(),
        ),
    }
    for proj in master_data["projects"]:
        section_name, tail_bullets = proj_slots[proj["project_id"]]
        for b_orig, b_tail in zip(proj["bullets"], tail_bullets):
            diffs.append(
                _make_diff_entry(
                    section_name,
                    f"Bullet #{b_orig['index'] + 1}",
                    b_orig["text"],
                    b_tail,
                    8.0,
                )
            )

    return diffs


def _supports_temperature(model: str) -> bool:
    """Only legacy GPT-3.5 / GPT-4 / GPT-4o / GPT-4.1 models accept explicit temperature."""
    m = model.strip().lower()
    return m.startswith(("gpt-4", "gpt-3.5"))


def _call_with_temperature_fallback(parse_fn, kwargs: Dict[str, Any]):
    """Invoke an OpenAI parse call and retry without temperature if the model rejects it."""
    try:
        return parse_fn(**kwargs)
    except Exception as exc:
        if "temperature" in kwargs and "temperature" in str(exc).lower():
            retry_kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
            return parse_fn(**retry_kwargs)
        raise


def tailor_resume_to_jd(
    job_description: str,
    api_key: str,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    master_content_path: Path = DEFAULT_CONTENT_PATH,
) -> Tuple[TailoredResumeOutput, TokenUsageInfo, List[DiffEntry]]:
    """Tailor mutable resume content to a pasted JD using OpenAI Structured Outputs."""
    cleaned_jd = clean_job_description(job_description)
    if len(cleaned_jd) < 40:
        raise ValueError("Please paste a complete Job Description (at least 40 characters).")

    if not api_key or not api_key.strip():
        raise ValueError("Missing OPENAI_API_KEY. Set it in Streamlit Secrets or .env.")

    master_data = load_master_mutable_content(master_content_path)
    compact_payload = build_compact_master_payload(master_data)

    user_prompt = (
        "JOB DESCRIPTION:\n"
        f"{cleaned_jd}\n\n"
        "MASTER MUTABLE RESUME CONTENT (respect each slot's target_chars limit):\n"
        f"{json.dumps(compact_payload, ensure_ascii=False, separators=(',', ':'))}"
    )

    client_kwargs: Dict[str, Any] = {"api_key": api_key.strip()}
    if base_url and base_url.strip():
        client_kwargs["base_url"] = base_url.strip()
    client = OpenAI(**client_kwargs)

    t0 = time.perf_counter()
    parsed_output: Optional[TailoredResumeOutput] = None
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    use_responses_api = not (base_url and base_url.strip())
    if use_responses_api:
        try:
            resp_kwargs: Dict[str, Any] = {
                "model": model,
                "instructions": SYSTEM_PROMPT,
                "input": user_prompt,
                "text_format": TailoredResumeOutput,
                "store": False,
            }
            if _supports_temperature(model):
                resp_kwargs["temperature"] = 0.2
            response = _call_with_temperature_fallback(client.responses.parse, resp_kwargs)
            parsed_output = response.output_parsed
            if response.usage is not None:
                prompt_tokens = int(getattr(response.usage, "input_tokens", 0) or 0)
                completion_tokens = int(getattr(response.usage, "output_tokens", 0) or 0)
                total_tokens = int(
                    getattr(response.usage, "total_tokens", prompt_tokens + completion_tokens)
                    or (prompt_tokens + completion_tokens)
                )
        except Exception as exc:
            # Fall back to chat.completions.parse if Responses API is unsupported on an endpoint.
            if "responses" not in str(exc).lower() and "404" not in str(exc):
                raise

    if parsed_output is None:
        chat_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": TailoredResumeOutput,
        }
        if _supports_temperature(model):
            chat_kwargs["temperature"] = 0.2
        completion = _call_with_temperature_fallback(client.chat.completions.parse, chat_kwargs)
        msg = completion.choices[0].message
        if getattr(msg, "refusal", None):
            raise RuntimeError(f"OpenAI refused structured output: {msg.refusal}")
        parsed_output = msg.parsed
        if completion.usage is not None:
            prompt_tokens = int(getattr(completion.usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(completion.usage, "completion_tokens", 0) or 0)
            total_tokens = int(
                getattr(completion.usage, "total_tokens", prompt_tokens + completion_tokens)
                or (prompt_tokens + completion_tokens)
            )

    if parsed_output is None:
        raise RuntimeError("OpenAI did not return a parsed TailoredResumeOutput payload.")

    latency = round(time.perf_counter() - t0, 2)
    sanitized = _sanitize_output(parsed_output)

    usage = TokenUsageInfo(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens or (prompt_tokens + completion_tokens),
        estimated_cost_usd=estimate_api_cost(model, prompt_tokens, completion_tokens),
        latency_seconds=latency,
    )
    diffs = build_diff_entries(master_data, sanitized)
    return sanitized, usage, diffs
