"""V2 DOCX builder using dynamic docxtpl loop blocks, real hyperlinks, >=10pt Calibri, and .txt export."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches
from docxtpl import DocxTemplate, RichText

from src.fact_bank import FactBankStore
from src.schemas import DraftResumeContent, ResumePlan, WrittenSentence
from src.verifier import strip_markdown_bold

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE_PATH = ROOT_DIR / "templates" / "master_resume_template.docx"

SECTION_TITLES = {
    "summary": "PROFESSIONAL SUMMARY",
    "skills": "TECHNICAL SKILLS",
    "achievements": "KEY ACHIEVEMENTS",
    "experience": "PROFESSIONAL EXPERIENCE",
    "projects": "PROJECTS",
    "education": "EDUCATION",
    "certifications": "CERTIFICATIONS",
}


def _slugify_filename_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_")


def build_output_filenames(
    store: FactBankStore,
    company_name: str = "",
    target_role: str = "",
) -> Tuple[str, str, str]:
    """Generate clean ATS filenames like FirstName_LastName_Company_Role_Resume.pdf."""
    prof = store.static_profile
    parts = [
        _slugify_filename_part(prof.get("first_name", "Viswatej")),
        _slugify_filename_part(prof.get("last_name", "Bhamidipati")),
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
    return f"{stem}.pdf", f"{stem}.docx", f"{stem}.txt"


def markdown_bold_to_richtext(
    text: str,
    font: str = "Calibri",
    size_half_pts: int = 20,
    color: str = "222222",
) -> RichText:
    """Convert **bold** spans into >=10pt Calibri RichText runs."""
    rt = RichText()
    single_line = re.sub(r"\s*\n+\s*", " ", text).strip()
    tokens = re.split(r"(\*\*[^*\n]+\*\*)", single_line)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            rt.add(tok[2:-2], font=font, size=size_half_pts, color=color, bold=True)
        else:
            clean = tok.replace("**", "")
            if clean:
                rt.add(clean, font=font, size=size_half_pts, color=color, bold=False)
    return rt


def build_contact_richtext(tpl: DocxTemplate, store: FactBankStore) -> RichText:
    """Build contact line with authentic clickable Word hyperlinks for email, LinkedIn, and GitHub."""
    contact = store.static_profile["contact"]
    rt = RichText()

    rt.add(
        f"{contact['location']}  |  {contact['phone']}  |  ",
        font="Calibri",
        size=20,
        color="555555",
    )

    email = contact["email"].strip()
    email_id = tpl.build_url_id(f"mailto:{email}")
    rt.add(email, font="Calibri", size=20, color="0563C1", underline="single", url_id=email_id)

    li = contact.get("linkedin_url", "").strip()
    if li:
        rt.add("  |  ", font="Calibri", size=20, color="555555")
        li_id = tpl.build_url_id(li)
        li_display = re.sub(r"^https?://(?:www\.)?", "", li).rstrip("/")
        rt.add(li_display, font="Calibri", size=20, color="0563C1", underline="single", url_id=li_id)

    gh = contact.get("github_url", "").strip()
    if gh:
        rt.add("  |  ", font="Calibri", size=20, color="555555")
        gh_id = tpl.build_url_id(gh)
        gh_display = re.sub(r"^https?://(?:www\.)?", "", gh).rstrip("/")
        rt.add(gh_display, font="Calibri", size=20, color="0563C1", underline="single", url_id=gh_id)

    return rt


def _apply_page_size(docx_path: Path, page_size: Literal["Letter", "A4"]) -> None:
    """Ensure Letter (8.5x11in) or A4 (8.27x11.69in) and right-tab alignment."""
    doc = Document(str(docx_path))
    for sec in doc.sections:
        if page_size == "A4":
            sec.page_width = Inches(8.27)
            sec.page_height = Inches(11.69)
            right_tab_twips = 9890
        else:
            sec.page_width = Inches(8.5)
            sec.page_height = Inches(11.0)
            right_tab_twips = 10224

    if page_size == "A4":
        for p in doc.paragraphs:
            pPr = p._p.pPr
            if pPr is None:
                continue
            tabs = pPr.find(qn("w:tabs"))
            if tabs is not None:
                for tb in tabs.findall(qn("w:tab")):
                    if tb.get(qn("w:val")) == "right":
                        tb.set(qn("w:pos"), str(right_tab_twips))

    doc.save(str(docx_path))


def render_v2_docx(
    draft: DraftResumeContent,
    plan: ResumePlan,
    store: FactBankStore,
    output_docx_path: Path,
    *,
    page_size: Literal["Letter", "A4"] = "Letter",
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Path:
    """Render DraftResumeContent into the dynamic loop DOCX template."""
    tpl = DocxTemplate(str(template_path))
    prof = store.static_profile
    role_meta_by_id = {r["role_id"]: r for r in prof["experience_roles"]}
    sp_meta_by_id = {
        sp["subproject_id"]: sp
        for r in prof["experience_roles"]
        for sp in r["subprojects"]
    }
    proj_meta_by_id = {p["project_id"]: p for p in prof["projects"]}

    role_draft_map = {r.role_id: r for r in draft.roles}
    proj_draft_map = {p.project_id: p for p in draft.projects}

    sections: List[Dict[str, Any]] = []
    for sec_key in plan.section_order:
        if sec_key == "summary":
            sections.append(
                {
                    "kind": "summary",
                    "title": SECTION_TITLES["summary"],
                    "summary_text": " ".join(
                        strip_markdown_bold(s.text) for s in draft.summary_sentences
                    ),
                }
            )
        elif sec_key == "skills" and draft.skill_rows:
            sections.append(
                {
                    "kind": "skills",
                    "title": SECTION_TITLES["skills"],
                    "skill_rows": [
                        {"label": r.category_label, "values": ", ".join(r.skills)}
                        for r in draft.skill_rows
                        if r.skills
                    ],
                }
            )
        elif sec_key == "achievements" and draft.achievements:
            sections.append(
                {
                    "kind": "bullets",
                    "title": SECTION_TITLES["achievements"],
                    "bullets": [{"rt": markdown_bold_to_richtext(b.text)} for b in draft.achievements],
                }
            )
        elif sec_key == "experience":
            rendered_roles: List[Dict[str, Any]] = []
            for p_role in plan.roles:
                r_meta = role_meta_by_id[p_role.role_id]
                d_role = role_draft_map.get(p_role.role_id)
                d_sp_map = {sp.subproject_id: sp for sp in d_role.subprojects} if d_role else {}
                subprojects_out: List[Dict[str, Any]] = []
                for p_sp in p_role.subprojects:
                    d_sp = d_sp_map.get(p_sp.subproject_id)
                    if not d_sp or not d_sp.bullets:
                        continue
                    subprojects_out.append(
                        {
                            "title": sp_meta_by_id[p_sp.subproject_id]["title"],
                            "bullets": [{"rt": markdown_bold_to_richtext(b.text)} for b in d_sp.bullets],
                        }
                    )
                if subprojects_out:
                    rendered_roles.append(
                        {
                            "title": r_meta["title"],
                            "project_tag": r_meta["project_tag"],
                            "dates": r_meta["dates"],
                            "company": r_meta["company"],
                            "location": r_meta["location"],
                            "subprojects": subprojects_out,
                        }
                    )
            if rendered_roles:
                sections.append(
                    {
                        "kind": "experience",
                        "title": SECTION_TITLES["experience"],
                        "roles": rendered_roles,
                    }
                )
        elif sec_key == "projects" and (draft.projects_compact_line is not None or draft.projects):
            compact_rt = (
                markdown_bold_to_richtext(draft.projects_compact_line.text)
                if draft.projects_compact_line is not None
                else None
            )
            proj_out: List[Dict[str, Any]] = []
            for p_proj in plan.projects:
                d_proj = proj_draft_map.get(p_proj.project_id)
                if not d_proj or not d_proj.bullets:
                    continue
                p_meta = proj_meta_by_id[p_proj.project_id]
                proj_out.append(
                    {
                        "title": p_meta["title"],
                        "stack": p_meta["stack"],
                        "bullets": [{"rt": markdown_bold_to_richtext(b.text)} for b in d_proj.bullets],
                    }
                )
            if compact_rt is not None or proj_out:
                sections.append(
                    {
                        "kind": "projects",
                        "title": SECTION_TITLES["projects"],
                        "compact_rt": compact_rt,
                        "projects": proj_out,
                    }
                )
        elif sec_key == "education":
            sections.append(
                {
                    "kind": "education",
                    "title": SECTION_TITLES["education"],
                    "education": prof["education"],
                }
            )
        elif sec_key == "certifications":
            sections.append(
                {
                    "kind": "certifications",
                    "title": SECTION_TITLES["certifications"],
                    "certifications": prof["certifications"],
                }
            )

    context = {
        "full_name": prof["full_name"].upper(),
        "headline": draft.headline,
        "contact_rt": build_contact_richtext(tpl, store),
        "sections": sections,
    }

    tpl.render(context, autoescape=True)
    output_docx_path = Path(output_docx_path)
    output_docx_path.parent.mkdir(parents=True, exist_ok=True)
    tpl.save(str(output_docx_path))
    _apply_page_size(output_docx_path, page_size)
    return output_docx_path


def tighten_docx_spacing_within_floor(docx_path: Path, step: int) -> Optional[str]:
    """Adjust paragraph padding/margins strictly within layout floor (margin >= 0.5in, line >= 1.0, font >= 10pt)."""
    if step <= 0:
        return None

    # Never go below 0.50 in margins or 1.0 line spacing (240 twips)
    presets = {
        1: {"padding_scale": 0.75, "margin_tb": 0.52},
        2: {"padding_scale": 0.55, "margin_tb": 0.50},
    }
    cfg = presets.get(step, presets[2])

    doc = Document(str(docx_path))
    for para in doc.paragraphs:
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
                        spacing.set(qn(attr_name), str(max(0, int(round(val * cfg["padding_scale"])))))
            # Enforce line spacing >= 1.0 (240 twips)
            line_raw = spacing.get(qn("w:line"))
            if line_raw is not None and line_raw.isdigit() and int(line_raw) > 240:
                spacing.set(qn("w:line"), "240")

    for sec in doc.sections:
        sec.top_margin = Inches(max(0.50, cfg["margin_tb"]))
        sec.bottom_margin = Inches(max(0.50, cfg["margin_tb"]))

    doc.save(str(docx_path))
    return (
        f"Floor-safe spacing fit Step {step}: trimmed paragraph padding "
        f"(line>=1.0, top/bottom margins={cfg['margin_tb']}in)."
    )


def build_plain_text_resume(
    draft: DraftResumeContent,
    plan: ResumePlan,
    store: FactBankStore,
) -> str:
    """Export an ATS-clean plain-text (.txt) version of the tailored resume."""
    prof = store.static_profile
    contact = prof["contact"]
    role_meta_by_id = {r["role_id"]: r for r in prof["experience_roles"]}
    sp_meta_by_id = {
        sp["subproject_id"]: sp
        for r in prof["experience_roles"]
        for sp in r["subprojects"]
    }
    proj_meta_by_id = {p["project_id"]: p for p in prof["projects"]}
    role_draft_map = {r.role_id: r for r in draft.roles}
    proj_draft_map = {p.project_id: p for p in draft.projects}

    contact_parts = [contact["location"], contact["phone"], contact["email"]]
    if contact.get("linkedin_url"):
        contact_parts.append(contact["linkedin_url"])
    if contact.get("github_url"):
        contact_parts.append(contact["github_url"])

    lines: List[str] = [
        prof["full_name"].upper(),
        draft.headline,
        " | ".join(contact_parts),
        "",
    ]

    for sec_key in plan.section_order:
        if sec_key == "summary":
            lines.extend([
                SECTION_TITLES["summary"],
                " ".join(strip_markdown_bold(s.text) for s in draft.summary_sentences),
                "",
            ])
        elif sec_key == "skills" and draft.skill_rows:
            lines.append(SECTION_TITLES["skills"])
            for r in draft.skill_rows:
                if r.skills:
                    lines.append(f"{r.category_label}: {', '.join(r.skills)}")
            lines.append("")
        elif sec_key == "achievements" and draft.achievements:
            lines.append(SECTION_TITLES["achievements"])
            for b in draft.achievements:
                lines.append(f"• {strip_markdown_bold(b.text)}")
            lines.append("")
        elif sec_key == "experience":
            lines.append(SECTION_TITLES["experience"])
            for p_role in plan.roles:
                r_meta = role_meta_by_id[p_role.role_id]
                d_role = role_draft_map.get(p_role.role_id)
                d_sp_map = {sp.subproject_id: sp for sp in d_role.subprojects} if d_role else {}
                lines.append(f"{r_meta['title']} | {r_meta['project_tag']} ({r_meta['dates']})")
                lines.append(f"{r_meta['company']} · {r_meta['location']}")
                for p_sp in p_role.subprojects:
                    d_sp = d_sp_map.get(p_sp.subproject_id)
                    if not d_sp or not d_sp.bullets:
                        continue
                    lines.append(sp_meta_by_id[p_sp.subproject_id]["title"])
                    for b in d_sp.bullets:
                        lines.append(f"• {strip_markdown_bold(b.text)}")
            lines.append("")
        elif sec_key == "projects" and (draft.projects_compact_line is not None or draft.projects):
            lines.append(SECTION_TITLES["projects"])
            if draft.projects_compact_line is not None:
                lines.append(f"• {strip_markdown_bold(draft.projects_compact_line.text)}")
            for p_proj in plan.projects:
                d_proj = proj_draft_map.get(p_proj.project_id)
                if not d_proj or not d_proj.bullets:
                    continue
                p_meta = proj_meta_by_id[p_proj.project_id]
                lines.append(f"{p_meta['title']} | Stack: {p_meta['stack']}")
                for b in d_proj.bullets:
                    lines.append(f"• {strip_markdown_bold(b.text)}")
            lines.append("")
        elif sec_key == "education":
            lines.append(SECTION_TITLES["education"])
            for edu in prof["education"]:
                lines.append(f"{edu['degree']} — {edu['institution']}")
            lines.append("")
        elif sec_key == "certifications":
            lines.append(SECTION_TITLES["certifications"])
            for cert in prof["certifications"]:
                lines.append(cert)
            lines.append("")

    return "\n".join(lines).strip() + "\n"
