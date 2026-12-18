"""Pydantic schemas for the V2 multi-stage, fact-locked ATS resume engine."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Stage A: JD Analyzer
# ---------------------------------------------------------------------------

class JDRequirement(BaseModel):
    """Single extracted requirement from a Job Description."""

    text: str = Field(description="Concise requirement phrase from the JD")
    canonical_skills: List[str] = Field(
        default_factory=list,
        description="Matching canonical skill names from ontology or raw tool names",
    )
    weight: int = Field(description="3 for must-have, 1 for nice-to-have")
    category: str = Field(description="Theme category, e.g. platform, engineering, operations, governance, soft")


class JDProfile(BaseModel):
    """Structured analysis of a Job Description."""

    role_title: str
    company: str
    seniority: str
    min_years: Optional[float] = None
    domain: str
    must_have: List[JDRequirement] = Field(default_factory=list)
    nice_to_have: List[JDRequirement] = Field(default_factory=list)
    responsibility_themes: List[str] = Field(default_factory=list)
    soft_skill_themes: List[str] = Field(default_factory=list)
    ats_phrases: List[str] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)
    mentions_azure_cert: bool = False
    is_ai_heavy: bool = False


# ---------------------------------------------------------------------------
# Stage B: Deterministic Evidence Mapper
# ---------------------------------------------------------------------------

class CoverageItem(BaseModel):
    """Mapping between a JD requirement and candidate fact IDs."""

    requirement_text: str
    weight: int
    is_must_have: bool
    canonical_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    fact_ids: List[str] = Field(default_factory=list)
    strength: Literal["strong", "bridge", "none"]
    bridge_notes: List[str] = Field(default_factory=list)


class EvidenceIntakeQuestion(BaseModel):
    """Targeted Evidence Intake question for weak or missing must-haves."""

    question_id: str
    requirement_text: str
    question: str
    suggested_role_id: str
    suggested_project_id: str
    suggested_skills: List[str] = Field(default_factory=list)
    suggested_capabilities: List[str] = Field(default_factory=list)


class CoverageMap(BaseModel):
    """Full requirement-to-fact coverage mapping and Evidence Intake prompts."""

    items: List[CoverageItem] = Field(default_factory=list)
    intake_questions: List[EvidenceIntakeQuestion] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage C: Selector / Planner
# ---------------------------------------------------------------------------

class PlannedBullet(BaseModel):
    """Single selected fact and target variant length."""

    fact_id: str
    variant: Literal["short", "medium", "long"] = "medium"


class PlannedSubproject(BaseModel):
    """Ordered subproject within an experience role."""

    subproject_id: str
    title: str
    bullets: List[PlannedBullet] = Field(default_factory=list)


class PlannedRole(BaseModel):
    """Ordered experience role."""

    role_id: str
    subprojects: List[PlannedSubproject] = Field(default_factory=list)


class PlannedProject(BaseModel):
    """Ordered independent project."""

    project_id: str
    title: str
    stack: str
    bullets: List[PlannedBullet] = Field(default_factory=list)


class PlannedSkillGroup(BaseModel):
    """Skill category row to render (all skills guaranteed evidenced)."""

    category_label: str
    skills: List[str] = Field(default_factory=list)


class ResumePlan(BaseModel):
    """Line-budgeted selection and ordering plan restricted to real fact IDs."""

    section_order: List[str] = Field(default_factory=list)
    headline_keywords: List[str] = Field(default_factory=list)
    achievement_facts: List[PlannedBullet] = Field(default_factory=list)
    skill_groups: List[PlannedSkillGroup] = Field(default_factory=list)
    roles: List[PlannedRole] = Field(default_factory=list)
    projects_mode: Literal["full", "compact", "omitted"] = "omitted"
    projects: List[PlannedProject] = Field(default_factory=list)
    certifications_list: List[str] = Field(default_factory=list)
    estimated_lines: int = 0


# ---------------------------------------------------------------------------
# Stage D: Writer (LLM structured output + traceability)
# ---------------------------------------------------------------------------

class WrittenSentence(BaseModel):
    """Single generated sentence or bullet traced to source fact IDs."""

    text: str
    source_fact_ids: List[str] = Field(default_factory=list)


class WrittenSkillRow(BaseModel):
    """Category row in Technical Skills."""

    category_label: str
    skills: List[str] = Field(default_factory=list)


class WrittenSubproject(BaseModel):
    """Tailored bullets and tailored heading for one subproject."""

    subproject_id: str
    title: Optional[str] = None
    bullets: List[WrittenSentence] = Field(default_factory=list)


class WrittenRole(BaseModel):
    """Tailored bullets for one role."""

    role_id: str
    subprojects: List[WrittenSubproject] = Field(default_factory=list)


class WrittenProject(BaseModel):
    """Tailored bullets for one independent project."""

    project_id: str
    bullets: List[WrittenSentence] = Field(default_factory=list)


class DraftResumeContent(BaseModel):
    """Complete tailored draft with mandatory per-sentence fact traceability."""

    headline: str
    summary_sentences: List[WrittenSentence] = Field(default_factory=list)
    achievements: List[WrittenSentence] = Field(default_factory=list)
    skill_rows: List[WrittenSkillRow] = Field(default_factory=list)
    roles: List[WrittenRole] = Field(default_factory=list)
    projects_compact_line: Optional[WrittenSentence] = None
    projects: List[WrittenProject] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage E: Deterministic Verifier
# ---------------------------------------------------------------------------

class VerifierViolation(BaseModel):
    """Single verification failure detected by deterministic code checks."""

    rule: str
    location: str
    message: str
    severity: Literal["hard", "warning"] = "hard"
    fact_ids: List[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    """Full audit result from the deterministic verifier."""

    passed: bool
    violations: List[VerifierViolation] = Field(default_factory=list)
    repaired_locations: List[str] = Field(default_factory=list)
    fell_back_to_raw_locations: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage G & Section 8/9: Deterministic Match Report & Application Assist
# ---------------------------------------------------------------------------

class KeywordHit(BaseModel):
    """Count and locations of an ATS phrase in the final resume."""

    phrase: str
    count: int
    sections: List[str] = Field(default_factory=list)
    status: Literal["present", "bridged", "honest gap"]


class GapActionItem(BaseModel):
    """Actionable guidance for a missing or weak JD requirement."""

    requirement_text: str
    action_type: Literal["evidence_intake", "cover_note", "interview_prep"]
    guidance: str


class InterviewPrepItem(BaseModel):
    """Likely interviewer question + STAR skeleton sourced from fact bank."""

    bullet_text: str
    source_fact_ids: List[str] = Field(default_factory=list)
    likely_question: str
    star_answer_skeleton: str
    risk_note: Optional[str] = None


class MatchReport(BaseModel):
    """Deterministic ATS coverage, first-screen visibility, gaps, and prep."""

    must_have_coverage: float
    nice_to_have_coverage: float
    first_screen_score: float
    keyword_hits: List[KeywordHit] = Field(default_factory=list)
    low_hit_top_phrases: List[str] = Field(default_factory=list)
    gap_list: List[GapActionItem] = Field(default_factory=list)
    years_gap_note: Optional[str] = None
    skill_evidence_map: Dict[str, List[str]] = Field(default_factory=dict)
    bridge_log: List[str] = Field(default_factory=list)
    interview_prep: List[InterviewPrepItem] = Field(default_factory=list)


class ScreeningQA(BaseModel):
    """Likely screening question and fact-backed answer."""

    question: str
    answer: str
    source_fact_ids: List[str] = Field(default_factory=list)


class ApplicationAssistOutputs(BaseModel):
    """Tailored outreach message, cover note, talking points, and screening Q&As."""

    recruiter_message: str
    cover_note: str
    talking_points: List[str] = Field(default_factory=list)
    screening_qas: List[ScreeningQA] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Runtime, Layout & UI Payloads
# ---------------------------------------------------------------------------

class LLMStageLog(BaseModel):
    """Safe per-call telemetry (never stores API keys)."""

    stage: str
    model: str
    request_id: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0
    api_mode: str = "responses"


class TokenUsageInfo(BaseModel):
    """Aggregated OpenAI token usage and estimated USD cost across pipeline stages."""

    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    pricing_is_fallback: bool = False
    latency_seconds: float
    stage_logs: List[LLMStageLog] = Field(default_factory=list)


class PDFVerificationResult(BaseModel):
    """Result of DOCX -> LibreOffice PDF conversion and PyMuPDF layout checks."""

    pdf_bytes: bytes
    docx_bytes: bytes
    plain_text: str = ""
    page_count: int
    ats_text_selectable: bool
    chars_per_page: List[int] = Field(default_factory=list)
    page_images_png: List[bytes] = Field(default_factory=list)
    page2_fill_pct: Optional[float] = None
    link_urls: List[str] = Field(default_factory=list)
    min_font_pt: Optional[float] = None
    min_margin_inches: Optional[float] = None
    min_line_spacing: Optional[float] = None
    layout_actions: List[str] = Field(default_factory=list)
    adjustment_note: Optional[str] = None


class DiffEntry(BaseModel):
    """Traceable item linking generated resume output back to master fact IDs."""

    section: str
    slot_label: str
    source_fact_ids: List[str] = Field(default_factory=list)
    original_facts_text: str
    tailored_text: str


class TailoringRunResult(BaseModel):
    """Complete end-to-end V2 output stored in Streamlit session_state."""

    jd_profile: JDProfile
    coverage_map: CoverageMap
    plan: ResumePlan
    draft: DraftResumeContent
    verification_report: VerificationReport
    match_report: MatchReport
    assist_outputs: ApplicationAssistOutputs
    usage: TokenUsageInfo
    diffs: List[DiffEntry]
    pdf_result: PDFVerificationResult
    pdf_filename: str
    docx_filename: str
    txt_filename: str
    report_json_str: str
    report_md_str: str
