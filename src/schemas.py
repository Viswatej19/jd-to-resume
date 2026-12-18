"""Pydantic schemas for strict OpenAI Structured Outputs, ATS reporting, and runtime results."""
from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class KeyAchievementsSlots(BaseModel):
    """Exact 5 Key Achievements bullets matching master_resume.docx."""

    b0: str = Field(description="Achievement bullet 0 (master: Genie agent 150+ DAU)")
    b1: str = Field(description="Achievement bullet 1 (master: 70% faster 340B processing)")
    b2: str = Field(description="Achievement bullet 2 (master: $5M cost savings)")
    b3: str = Field(description="Achievement bullet 3 (master: ~90 min to <25s chargeback automation)")
    b4: str = Field(description="Achievement bullet 4 (master: Promoted Jan 2026)")

    def as_list(self) -> List[str]:
        return [self.b0, self.b1, self.b2, self.b3, self.b4]


class TechnicalSkillsSlots(BaseModel):
    """Exact 7 Technical Skills category rows matching master_resume.docx."""

    languages: str = Field(description="Comma-separated values for Languages row (no label prefix)")
    databricks: str = Field(description="Comma-separated values for Databricks row (no label prefix)")
    data_platforms: str = Field(description="Comma-separated values for Data Platforms row (no label prefix)")
    ai_genai: str = Field(description="Comma-separated values for AI / GenAI row (no label prefix)")
    data_engineering: str = Field(description="Comma-separated values for Data Engineering row (no label prefix)")
    cloud_devops: str = Field(description="Comma-separated values for Cloud & DevOps row (no label prefix)")
    soft_skills: str = Field(description="Comma-separated values for Soft Skills row (no label prefix)")

    def as_dict(self) -> Dict[str, str]:
        return {
            "languages": self.languages,
            "databricks": self.databricks,
            "data_platforms": self.data_platforms,
            "ai_genai": self.ai_genai,
            "data_engineering": self.data_engineering,
            "cloud_devops": self.cloud_devops,
            "soft_skills": self.soft_skills,
        }


class Exp340bAutomationSlots(BaseModel):
    """Exact 7 bullets for Senior Data Engineering Analyst -> 340B Automation."""

    b0: str
    b1: str
    b2: str
    b3: str
    b4: str
    b5: str
    b6: str

    def as_list(self) -> List[str]:
        return [self.b0, self.b1, self.b2, self.b3, self.b4, self.b5, self.b6]


class Exp340bGenieSlots(BaseModel):
    """Exact 5 bullets for Senior Data Engineering Analyst -> 340B CE Portal Genie Agent."""

    b0: str
    b1: str
    b2: str
    b3: str
    b4: str

    def as_list(self) -> List[str]:
        return [self.b0, self.b1, self.b2, self.b3, self.b4]


class ExpPocosReportingSlots(BaseModel):
    """Exact 9 bullets for Data Engineering Analyst -> Enterprise Reporting, Data Migration & Governance."""

    b0: str
    b1: str
    b2: str
    b3: str
    b4: str
    b5: str
    b6: str
    b7: str
    b8: str

    def as_list(self) -> List[str]:
        return [
            self.b0,
            self.b1,
            self.b2,
            self.b3,
            self.b4,
            self.b5,
            self.b6,
            self.b7,
            self.b8,
        ]


class ExpPocosDecommissionSlots(BaseModel):
    """Exact 4 bullets for Data Engineering Analyst -> Decommission Management & Automation."""

    b0: str
    b1: str
    b2: str
    b3: str

    def as_list(self) -> List[str]:
        return [self.b0, self.b1, self.b2, self.b3]


class ExperienceSlots(BaseModel):
    """Locked experience structure matching the 2 roles and 4 subprojects."""

    optum_senior_de_340b_automation: Exp340bAutomationSlots
    optum_senior_de_340b_genie_agent: Exp340bGenieSlots
    optum_de_analyst_pocos_reporting: ExpPocosReportingSlots
    optum_de_analyst_pocos_decommission: ExpPocosDecommissionSlots


class Project3BulletSlots(BaseModel):
    """Exact 3 bullets for an independent project."""

    b0: str
    b1: str
    b2: str

    def as_list(self) -> List[str]:
        return [self.b0, self.b1, self.b2]


class ProjectSlots(BaseModel):
    """Locked project structure matching the 2 independent projects."""

    ai_health_analyser: Project3BulletSlots
    youtube_content_automation: Project3BulletSlots


class KeywordMatchItem(BaseModel):
    """Tier 1 direct-evidence JD keyword woven into the tailored resume."""

    keyword: str = Field(description="Exact JD keyword/phrase present in master resume")
    placed_in: str = Field(description="Resume section(s) where emphasized, e.g. Summary, Skills, 340B")


class KeywordBridgeItem(BaseModel):
    """Tier 2 semantic-equivalence keyword bridged truthfully."""

    jd_keyword: str = Field(description="JD phrasing/category keyword")
    master_evidence: str = Field(description="Concrete tool or experience in master resume")
    resume_phrasing: str = Field(description="Truthful bridged phrasing used in tailored resume")


class KeywordExclusionItem(BaseModel):
    """Tier 3 unevidenced JD keyword excluded to prevent hallucination."""

    jd_keyword: str = Field(description="Skill/tool/domain from JD absent in master resume")
    reason: str = Field(description="Concise 1-line reason why omitted")


class ATSKeywordReport(BaseModel):
    """Structured ATS grounding & coverage breakdown."""

    estimated_ats_score: int = Field(
        description="Estimated ATS match score from 0 to 100 based on JD keyword coverage"
    )
    jd_role_summary: str = Field(
        description="Concise 1-sentence summary of the target role and primary tech priorities"
    )
    matched_tier1_keywords: List[KeywordMatchItem]
    bridged_tier2_keywords: List[KeywordBridgeItem]
    excluded_tier3_keywords: List[KeywordExclusionItem]


class TailoredResumeOutput(BaseModel):
    """Complete OpenAI Structured Output payload for resume tailoring."""

    professional_summary: str = Field(
        description="Tailored Professional Summary within +/-5% of original character count; plain text without **"
    )
    key_achievements: KeyAchievementsSlots
    technical_skills: TechnicalSkillsSlots
    experience: ExperienceSlots
    projects: ProjectSlots
    ats_report: ATSKeywordReport


class TokenUsageInfo(BaseModel):
    """OpenAI API token usage and estimated USD cost."""

    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_seconds: float


class DiffEntry(BaseModel):
    """Single slot comparison between master and tailored resume."""

    section: str
    slot_label: str
    original_text: str
    tailored_text: str
    original_chars: int
    tailored_chars: int
    delta_pct: float
    within_limit: bool


class PDFVerificationResult(BaseModel):
    """Result of DOCX -> LibreOffice PDF conversion and PyMuPDF verification."""

    pdf_bytes: bytes
    docx_bytes: bytes
    page_count: int
    ats_text_selectable: bool
    chars_per_page: List[int]
    page_images_png: List[bytes]
    spacing_adjustment_step: int = 0
    adjustment_note: Optional[str] = None


class TailoringRunResult(BaseModel):
    """End-to-end result stored in Streamlit session_state."""

    tailored_output: TailoredResumeOutput
    usage: TokenUsageInfo
    diffs: List[DiffEntry]
    verification: PDFVerificationResult
    pdf_filename: str
    docx_filename: str
