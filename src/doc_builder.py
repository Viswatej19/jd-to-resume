"""DOCX generation via docxtpl and safe spacing micro-adjustments via python-docx."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches
from docxtpl import DocxTemplate, RichText

from src.schemas import (
    Exp340bAutomationSlots,
    Exp340bGenieSlots,
    ExpPocosDecommissionSlots,
    ExpPocosReportingSlots,
    ExperienceSlots,
    KeyAchievementsSlots,
    Project3BulletSlots,
    ProjectSlots,
    TailoredResumeOutput,
    TechnicalSkillsSlots,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE_PATH = ROOT_DIR / "templates" / "master_resume_template.docx"
DEFAULT_STATIC_PROFILE_PATH = ROOT_DIR / "config" / "static_profile.json"
DEFAULT_MUTABLE_CONTENT_PATH = ROOT_DIR / "config" / "master_mutable_content.json"


def load_static_profile(path: Path = DEFAULT_STATIC_PROFILE_PATH) -> Dict[str, Any]:
    """Load static profile metadata used for filenames and UI summaries."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _slugify_filename_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_")
    return cleaned


def build_output_filenames(
    company_name: str = "",
    target_role: str = "",
    static_profile_path: Path = DEFAULT_STATIC_PROFILE_PATH,
) -> tuple[str, str]:
    """Generate clean ATS filenames like FirstName_LastName_Company_Resume.pdf."""
    profile = load_static_profile(static_profile_path)
    parts = [
        _slugify_filename_part(profile.get("first_name", "Viswatej")),
        _slugify_filename_part(profile.get("last_name", "Bhamidipati")),
    ]
    comp = _slugify_filename_part(company_name)
    role = _slugify_filename_part(target_role)
    if comp:
        parts.append(comp)
    if role:
        parts.append(role)
    if not comp and not role:
        parts.append("Tailored")
    parts.append("Resume")
    stem = "_".join(p for p in parts if p)
    return f"{stem}.pdf", f"{stem}.docx"


def markdown_bold_to_richtext(
    text: str,
    font: str = "Calibri",
    size_half_pts: int = 19,
    color: str = "222222",
) -> RichText:
    """Convert **bold** markers into docxtpl RichText runs matching master XML styling."""
    rt = RichText()
    single_line = re.sub(r"\s*\n+\s*", " ", text).strip()
    tokens = re.split(r"(\*\*[^*\n]+\*\*)", single_line)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            rt.add(
                tok[2:-2],
                font=font,
                size=size_half_pts,
                color=color,
                bold=True,
            )
        else:
            clean = tok.replace("**", "")
            if clean:
                rt.add(
                    clean,
                    font=font,
                    size=size_half_pts,
                    color=color,
                    bold=False,
                )
    return rt


def build_docxtpl_context(tailored: TailoredResumeOutput) -> Dict[str, Any]:
    """Map TailoredResumeOutput into the exact 44 template variables."""
    context: Dict[str, Any] = {
        "professional_summary": re.sub(
            r"\s*\n+\s*", " ", tailored.professional_summary
        ).strip(),
        "skills": {
            k: re.sub(r"\s*\n+\s*", " ", v).strip()
            for k, v in tailored.technical_skills.as_dict().items()
        },
    }

    groups = [
        ("ach", tailored.key_achievements.as_list()),
        ("exp_340b_auto", tailored.experience.optum_senior_de_340b_automation.as_list()),
        ("exp_340b_genie", tailored.experience.optum_senior_de_340b_genie_agent.as_list()),
        ("exp_pocos_rep", tailored.experience.optum_de_analyst_pocos_reporting.as_list()),
        ("exp_pocos_dec", tailored.experience.optum_de_analyst_pocos_decommission.as_list()),
        ("proj_health", tailored.projects.ai_health_analyser.as_list()),
        ("proj_yt", tailored.projects.youtube_content_automation.as_list()),
    ]
    for prefix, bullets in groups:
        for idx, bullet in enumerate(bullets):
            context[f"{prefix}_{idx}"] = markdown_bold_to_richtext(bullet)

    return context


def render_tailored_docx(
    tailored: TailoredResumeOutput,
    output_docx_path: Path,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Path:
    """Inject tailored structured data into master_resume_template.docx using docxtpl."""
    tpl = DocxTemplate(str(template_path))
    context = build_docxtpl_context(tailored)
    tpl.render(context, autoescape=True)
    output_docx_path = Path(output_docx_path)
    output_docx_path.parent.mkdir(parents=True, exist_ok=True)
    tpl.save(str(output_docx_path))
    return output_docx_path


def build_master_baseline_output(
    mutable_content_path: Path = DEFAULT_MUTABLE_CONTENT_PATH,
) -> TailoredResumeOutput:
    """Construct a TailoredResumeOutput directly from master_mutable_content.json (no API call)."""
    from src.schemas import ATSKeywordReport

    data = json.loads(Path(mutable_content_path).read_text(encoding="utf-8"))
    exp_lookup: Dict[tuple[str, str], list[str]] = {}
    for role in data["experience"]:
        for sp in role["subprojects"]:
            exp_lookup[(role["role_id"], sp["subproject_id"])] = [
                b.get("master_markdown", b["text"]) for b in sp["bullets"]
            ]

    proj_lookup: Dict[str, list[str]] = {
        p["project_id"]: [b.get("master_markdown", b["text"]) for b in p["bullets"]]
        for p in data["projects"]
    }

    def _slot_dict(items: list[str]) -> Dict[str, str]:
        return {f"b{i}": val for i, val in enumerate(items)}

    return TailoredResumeOutput(
        professional_summary=data["professional_summary"]["text"],
        key_achievements=KeyAchievementsSlots(
            **_slot_dict([b.get("master_markdown", b["text"]) for b in data["key_achievements"]])
        ),
        technical_skills=TechnicalSkillsSlots(
            **{k: v["text"] for k, v in data["technical_skills"].items()}
        ),
        experience=ExperienceSlots(
            optum_senior_de_340b_automation=Exp340bAutomationSlots(
                **_slot_dict(exp_lookup[("optum_senior_de", "340b_automation")])
            ),
            optum_senior_de_340b_genie_agent=Exp340bGenieSlots(
                **_slot_dict(exp_lookup[("optum_senior_de", "340b_genie_agent")])
            ),
            optum_de_analyst_pocos_reporting=ExpPocosReportingSlots(
                **_slot_dict(exp_lookup[("optum_de_analyst", "pocos_reporting_migration")])
            ),
            optum_de_analyst_pocos_decommission=ExpPocosDecommissionSlots(
                **_slot_dict(exp_lookup[("optum_de_analyst", "pocos_decommission_automation")])
            ),
        ),
        projects=ProjectSlots(
            ai_health_analyser=Project3BulletSlots(
                **_slot_dict(proj_lookup["ai_health_analyser"])
            ),
            youtube_content_automation=Project3BulletSlots(
                **_slot_dict(proj_lookup["youtube_content_automation"])
            ),
        ),
        ats_report=ATSKeywordReport(
            estimated_ats_score=100,
            jd_role_summary="Master baseline verification sample (no OpenAI call).",
            matched_tier1_keywords=[],
            bridged_tier2_keywords=[],
            excluded_tier3_keywords=[],
        ),
    )


def tighten_docx_spacing(docx_path: Path, step: int) -> Optional[str]:
    """Micro-adjust paragraph spacing/margins in-place to resolve minor 3-page overflow.

    Returns a short human-readable description of the adjustment applied.
    """
    if step <= 0:
        return None

    # Progressive micro-tightening presets keeping font sizes completely intact
    presets = {
        1: {"spacing_scale": 0.85, "line_spacing": 0.985, "margin_tb": None},
        2: {"spacing_scale": 0.70, "line_spacing": 0.965, "margin_tb": None},
        3: {"spacing_scale": 0.55, "line_spacing": 0.945, "margin_tb": 0.50},
        4: {"spacing_scale": 0.40, "line_spacing": 0.925, "margin_tb": 0.46},
    }
    cfg = presets.get(step, presets[4])

    doc = Document(str(docx_path))

    for idx, para in enumerate(doc.paragraphs):
        pPr = para._p.pPr
        if pPr is None:
            continue
        spacing = pPr.find(qn("w:spacing"))
        if spacing is not None:
            for attr_name in ("w:before", "w:after"):
                raw = spacing.get(qn(attr_name))
                if raw is not None and raw.isdigit():
                    val = int(raw)
                    if val > 0:
                        spacing.set(qn(attr_name), str(max(0, int(round(val * cfg["spacing_scale"])))))

        # Slightly tighten line spacing on body/bullet/skill paragraphs (skip header lines 0..2)
        if idx >= 4 and para.text.strip():
            para.paragraph_format.line_spacing = cfg["line_spacing"]

    if cfg["margin_tb"] is not None:
        for sec in doc.sections:
            sec.top_margin = Inches(cfg["margin_tb"])
            sec.bottom_margin = Inches(cfg["margin_tb"])

    doc.save(str(docx_path))

    if cfg["margin_tb"] is not None:
        return (
            f"Auto-fit Step {step}: tightened paragraph spacing "
            f"(line={cfg['line_spacing']}) and top/bottom margins ({cfg['margin_tb']} in) to lock 2 pages."
        )
    return (
        f"Auto-fit Step {step}: micro-adjusted paragraph spacing "
        f"(line={cfg['line_spacing']}) to lock 2 pages."
    )
