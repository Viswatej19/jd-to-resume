"""Personal ATS Resume Tailoring App (Streamlit + OpenAI Structured Outputs + LibreOffice)."""
from __future__ import annotations

import hmac
import os
import tempfile
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from src.doc_builder import (
    build_output_filenames,
    load_static_profile,
    render_tailored_docx,
)
from src.pdf_utils import LibreOfficeNotFoundError, convert_docx_bytes_to_verified_pdf
from src.schemas import PDFVerificationResult, TailoringRunResult
from src.tailor import clean_job_description, tailor_resume_to_jd

load_dotenv()

st.set_page_config(
    page_title="ATS Resume Tailor | Viswatej Bhamidipati",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_config_value(key: str, default: str = "") -> str:
    """Read configuration from Streamlit secrets first, falling back to environment/.env."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None:
                return str(val).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


def require_access_pin() -> None:
    """Gate the app behind APP_ACCESS_PIN when configured in secrets or .env."""
    expected_pin = get_config_value("APP_ACCESS_PIN", "")
    if not expected_pin:
        return

    if st.session_state.get("pin_authenticated"):
        return

    _, center_col, _ = st.columns([1.2, 1.3, 1.2])
    with center_col:
        st.markdown("### 🔒 Access Protected")
        st.caption("Enter the workspace PIN to unlock the ATS Resume Tailor.")
        with st.form("pin_gate_form", clear_on_submit=False):
            entered = st.text_input("Access PIN", type="password", placeholder="Enter PIN")
            submitted = st.form_submit_button("Unlock App", type="primary", width="stretch")
            if submitted:
                if hmac.compare_digest(entered, expected_pin):
                    st.session_state["pin_authenticated"] = True
                    st.rerun()
                else:
                    st.error("Incorrect PIN. Please try again.")
    st.stop()


def render_header(static_profile: dict) -> None:
    """Render compact top bar with master resume identity."""
    col_title, col_meta = st.columns([3, 1])
    with col_title:
        st.markdown("## 📄 Personal ATS Resume Tailor")
        st.caption(
            f"Master Profile: **{static_profile['full_name']}** · "
            f"{static_profile['document_layout']['page_size']} · "
            f"Locked {static_profile['document_layout']['target_page_count']}-Page Format "
            f"({static_profile['document_layout']['font_family']})"
        )
    with col_meta:
        model_name = get_config_value("OPENAI_MODEL", "gpt-4.1")
        st.markdown(
            f"<div style='text-align:right; padding-top:8px; color:#555; font-size:0.85rem;'>"
            f"Model: <code>{model_name}</code></div>",
            unsafe_allow_html=True,
        )


def run_tailoring_pipeline(
    jd_text: str,
    company_name: str,
    target_role: str,
) -> Optional[TailoringRunResult]:
    """Execute end-to-end JD tailoring -> DOCX -> verified 2-page PDF with live st.status."""
    api_key = get_config_value("OPENAI_API_KEY", "")
    model = get_config_value("OPENAI_MODEL", "gpt-4.1")
    base_url = get_config_value("OPENAI_BASE_URL", "") or None

    if not api_key:
        st.error(
            "Missing `OPENAI_API_KEY`. Add it in `.streamlit/secrets.toml`, `.env`, "
            "or Streamlit Community Cloud Secrets."
        )
        return None

    with st.status("Tailoring resume to Job Description...", expanded=True) as status:
        st.write("🔍 **Analyzing JD** — Cleaning text & preparing grounded master profile...")
        cleaned_jd = clean_job_description(jd_text)
        if len(cleaned_jd) < 40:
            status.update(label="Job Description is too short.", state="error", expanded=True)
            st.error("Please paste a full Job Description (at least 40 characters).")
            return None

        st.write(f"🧠 **Tailoring Content** — Calling `{model}` with strict 3-tier anti-hallucination schema...")
        tailored_output, usage, diffs = tailor_resume_to_jd(
            job_description=cleaned_jd,
            api_key=api_key,
            model=model,
            base_url=base_url,
        )

        st.write("📝 **Generating DOCX** — Injecting tailored content into `master_resume_template.docx`...")
        with tempfile.TemporaryDirectory(prefix="docx_build_") as tmp_dir:
            raw_docx_path = Path(tmp_dir) / "tailored.docx"
            render_tailored_docx(tailored_output, raw_docx_path)
            raw_docx_bytes = raw_docx_path.read_bytes()

        pdf_filename, docx_filename = build_output_filenames(company_name, target_role)

        st.write("📑 **Converting to 2-Page PDF** — Running headless LibreOffice & PyMuPDF verification...")
        try:
            verification = convert_docx_bytes_to_verified_pdf(raw_docx_bytes, target_pages=2)
            status.update(
                label=(
                    f"Complete — Verified {verification.page_count} Page(s) | "
                    f"ATS Match: {tailored_output.ats_report.estimated_ats_score}%"
                ),
                state="complete",
                expanded=False,
            )
        except LibreOfficeNotFoundError as exc:
            verification = PDFVerificationResult(
                pdf_bytes=b"",
                docx_bytes=raw_docx_bytes,
                page_count=0,
                ats_text_selectable=False,
                chars_per_page=[],
                page_images_png=[],
                spacing_adjustment_step=0,
                adjustment_note=str(exc),
            )
            status.update(
                label="DOCX generated (LibreOffice missing locally for PDF conversion)",
                state="complete",
                expanded=True,
            )

    return TailoringRunResult(
        tailored_output=tailored_output,
        usage=usage,
        diffs=diffs,
        verification=verification,
        pdf_filename=pdf_filename,
        docx_filename=docx_filename,
    )


def render_output_panel(result: TailoringRunResult) -> None:
    """Render download action bar, verification badge, and the 4 inspection tabs."""
    ver = result.verification
    report = result.tailored_output.ats_report

    # Action Bar
    dl_col1, dl_col2, badge_col = st.columns([1.15, 1.15, 2.2])
    with dl_col1:
        st.download_button(
            label="⬇️ Download PDF",
            data=ver.pdf_bytes,
            file_name=result.pdf_filename,
            mime="application/pdf",
            type="primary",
            disabled=not bool(ver.pdf_bytes),
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="📄 Download DOCX",
            data=ver.docx_bytes,
            file_name=result.docx_filename,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="secondary",
            width="stretch",
        )
    with badge_col:
        if ver.pdf_bytes:
            if ver.page_count == 2 and ver.ats_text_selectable:
                st.success("Verified: 2 Pages | ATS Text Selectable")
            elif ver.page_count == 2:
                st.warning("Verified: 2 Pages | Low selectable text detected")
            else:
                st.warning(
                    f"Page Count: {ver.page_count} Pages | "
                    f"{'ATS Text Selectable' if ver.ats_text_selectable else 'Check ATS Text'}"
                )
        else:
            st.warning("PDF unavailable (LibreOffice not installed locally) — DOCX ready")

    if ver.adjustment_note and ver.pdf_bytes:
        st.caption(f"ℹ️ {ver.adjustment_note}")

    tab_preview, tab_ats, tab_diff, tab_usage = st.tabs(
        ["📄 PDF Preview", "🎯 ATS Keyword Report", "🔍 Side-by-Side Diff", "📊 Usage"]
    )

    with tab_preview:
        if not ver.page_images_png:
            st.warning(ver.adjustment_note or "PDF preview could not be generated.")
        else:
            layout_mode = st.radio(
                "Preview Layout",
                options=["Side-by-Side", "Stacked (Full Width)"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if layout_mode == "Side-by-Side" and len(ver.page_images_png) == 2:
                p1_col, p2_col = st.columns(2)
                with p1_col:
                    st.image(
                        ver.page_images_png[0],
                        caption=f"Page 1 ({ver.chars_per_page[0]} ATS chars)",
                        width="stretch",
                    )
                with p2_col:
                    st.image(
                        ver.page_images_png[1],
                        caption=f"Page 2 ({ver.chars_per_page[1]} ATS chars)",
                        width="stretch",
                    )
            else:
                for idx, img_bytes in enumerate(ver.page_images_png):
                    chars = ver.chars_per_page[idx] if idx < len(ver.chars_per_page) else 0
                    st.image(
                        img_bytes,
                        caption=f"Page {idx + 1} ({chars} ATS chars)",
                        width="stretch",
                    )

    with tab_ats:
        score_col, info_col = st.columns([1, 2.5])
        with score_col:
            st.metric("Estimated ATS Match", f"{report.estimated_ats_score}%")
            st.progress(report.estimated_ats_score / 100.0)
        with info_col:
            st.markdown("**JD Focus Summary**")
            st.write(report.jd_role_summary)

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"#### ✅ Tier 1: Direct Evidence ({len(report.matched_tier1_keywords)})")
            if not report.matched_tier1_keywords:
                st.caption("No Tier 1 keywords logged.")
            for item in report.matched_tier1_keywords:
                st.markdown(f"- **{item.keyword}** — _{item.placed_in}_")

            st.markdown(f"#### 🔗 Tier 2: Semantic Bridges ({len(report.bridged_tier2_keywords)})")
            if not report.bridged_tier2_keywords:
                st.caption("No Tier 2 bridges needed.")
            for item in report.bridged_tier2_keywords:
                st.markdown(
                    f"- **{item.jd_keyword}** ← `{item.master_evidence}` "
                    f"→ _{item.resume_phrasing}_"
                )

        with c2:
            st.markdown(
                f"#### 🚫 Tier 3: Excluded / Missing JD Keywords ({len(report.excluded_tier3_keywords)})"
            )
            st.caption("Intentionally excluded to prevent hallucination.")
            if not report.excluded_tier3_keywords:
                st.success("All major JD requirements had direct or semantic grounding.")
            for item in report.excluded_tier3_keywords:
                st.markdown(f"- **{item.jd_keyword}** — {item.reason}")

    with tab_diff:
        changed_only = st.checkbox("Show modified slots only", value=False)
        out_of_bounds = sum(1 for d in result.diffs if not d.within_limit)
        changed_count = sum(1 for d in result.diffs if d.original_text != d.tailored_text)
        st.caption(
            f"{changed_count}/{len(result.diffs)} mutable slots refined · "
            f"{len(result.diffs) - out_of_bounds}/{len(result.diffs)} within strict ±5%/±8% character bounds."
        )

        current_section = None
        for d in result.diffs:
            is_changed = d.original_text != d.tailored_text
            if changed_only and not is_changed:
                continue
            if d.section != current_section:
                current_section = d.section
                st.markdown(f"##### {current_section}")

            delta_sign = "+" if d.delta_pct > 0 else ""
            status_icon = "✅" if d.within_limit else "⚠️"
            st.markdown(
                f"**{d.slot_label}** · "
                f"`{d.original_chars} → {d.tailored_chars} chars ({delta_sign}{d.delta_pct}%)` {status_icon}"
            )
            col_orig, col_tail = st.columns(2)
            with col_orig:
                st.caption("Original Master")
                st.info(d.original_text)
            with col_tail:
                st.caption("Tailored Output")
                if is_changed:
                    st.success(d.tailored_text)
                else:
                    st.info(d.tailored_text)

    with tab_usage:
        u = result.usage
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Prompt Tokens", f"{u.prompt_tokens:,}")
        m2.metric("Completion Tokens", f"{u.completion_tokens:,}")
        m3.metric("Total Tokens", f"{u.total_tokens:,}")
        m4.metric("Est. API Cost", f"${u.estimated_cost_usd:.5f}")
        st.caption(
            f"Model: `{u.model}` · Response Latency: `{u.latency_seconds:.2f}s` · "
            "Cost is an estimate based on standard public per-1M token rates."
        )


def main() -> None:
    require_access_pin()
    static_profile = load_static_profile()
    render_header(static_profile)
    st.divider()

    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        st.subheader("Target Job Description")
        meta_c1, meta_c2 = st.columns(2)
        with meta_c1:
            company_name = st.text_input(
                "Company Name (Optional)",
                placeholder="e.g., Databricks",
                help="Used only to format the downloaded filename.",
            )
        with meta_c2:
            target_role = st.text_input(
                "Target Role (Optional)",
                placeholder="e.g., Senior Data Engineer",
                help="Used only to format the downloaded filename.",
            )

        jd_text = st.text_area(
            "Paste Job Description",
            height=430,
            placeholder=(
                "Paste the complete Job Description here (responsibilities, required skills, "
                "preferred qualifications)...\n\n"
                "Static sections (name, contact, company titles, dates, education, certifications) "
                "remain locked while summary, achievements, skills, and bullets are tailored truthfully."
            ),
        )
        if jd_text.strip():
            st.caption(f"Pasted JD length: {len(jd_text.strip()):,} characters")

        tailor_clicked = st.button(
            "✨ Tailor Resume",
            type="primary",
            width="stretch",
        )

    with right_col:
        st.subheader("Tailored Resume & Verification")
        if tailor_clicked:
            try:
                result = run_tailoring_pipeline(
                    jd_text=jd_text,
                    company_name=company_name,
                    target_role=target_role,
                )
                if result is not None:
                    st.session_state["last_result"] = result
            except Exception as exc:
                st.error(f"Tailoring failed: {exc}")

        if "last_result" in st.session_state:
            render_output_panel(st.session_state["last_result"])
        else:
            st.info(
                "Paste a Job Description on the left and click **Tailor Resume** to generate a "
                "grounded, 2-page ATS-verified PDF & DOCX."
            )
            with st.expander("Loaded Master Template Structure", expanded=True):
                st.markdown(
                    f"- **Name:** {static_profile['full_name']}\n"
                    f"- **Headline:** {static_profile['headline']}\n"
                    "- **Mutable Sections:** Professional Summary, 5 Key Achievements, "
                    "7 Technical Skill Rows, 25 Experience Bullets (2 roles / 4 subprojects), "
                    "6 Project Bullets (2 projects)\n"
                    "- **Anti-Hallucination Policy:** 3-Tier Grounding + Absolute Facts Lock + "
                    "±5%/±8% Character Lock"
                )


if __name__ == "__main__":
    main()
