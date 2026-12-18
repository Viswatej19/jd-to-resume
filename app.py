"""Personal ATS Resume Tailor V2 — Selection-optimized, fact-locked resume engine."""
from __future__ import annotations

import hmac
import importlib
import os
import re
import sys
from typing import Literal, Optional

import streamlit as st
from dotenv import load_dotenv

try:
    from src.fact_bank import FactBankStore
    from src.schemas import TailoringRunResult
    from src.tailor import run_v2_pipeline
except ImportError:
    # Streamlit Community Cloud hot-reloads app.py after git pull while keeping old src.* in sys.modules
    for _mod in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
        sys.modules.pop(_mod, None)
    importlib.invalidate_caches()
    from src.fact_bank import FactBankStore
    from src.schemas import TailoringRunResult
    from src.tailor import run_v2_pipeline

load_dotenv()

st.set_page_config(
    page_title="ATS Resume Tailor V2 | Viswatej Bhamidipati",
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


def _parse_bool_flag(raw: str) -> Optional[bool]:
    val = raw.strip().lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    return None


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
        st.caption("Enter the workspace PIN to unlock the ATS Resume Tailor V2.")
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


def get_active_store() -> FactBankStore:
    """Load FactBankStore and apply any session-scoped contact link updates."""
    store = FactBankStore.load()
    if "override_linkedin_url" in st.session_state:
        store.static_profile["contact"]["linkedin_url"] = st.session_state["override_linkedin_url"]
    if "override_github_url" in st.session_state:
        store.static_profile["contact"]["github_url"] = st.session_state["override_github_url"]
    return store


def render_profile_links_editor(store: FactBankStore, missing: list[str]) -> bool:
    """Confirm and validate LinkedIn/GitHub URLs; refuse generation if invalid or unconfirmed."""
    li_cur = store.static_profile["contact"].get("linkedin_url", "")
    gh_cur = store.static_profile["contact"].get("github_url", "")

    if "links_confirmed" not in st.session_state:
        st.session_state["links_confirmed"] = not bool(missing)

    if missing:
        st.warning(
            "🔗 **Action Required (Q7):** Your master profile has missing or invalid LinkedIn/GitHub URLs "
            f"({', '.join(missing)}). Enter valid full URLs below before generating."
        )

    with st.expander("Profile Contact Links (Clickable Hyperlinks)", expanded=bool(missing)):
        with st.form("profile_links_form"):
            li_in = st.text_input(
                "LinkedIn Profile URL",
                value=li_cur,
                placeholder="https://www.linkedin.com/in/viswatejbhamidipatiprofile",
            )
            gh_in = st.text_input(
                "GitHub Profile URL",
                value=gh_cur,
                placeholder="https://github.com/Viswatej19",
            )
            confirmed_chk = st.checkbox(
                "Confirm these profile URLs are accurate and clickable",
                value=bool(st.session_state.get("links_confirmed", True)),
            )
            save_clicked = st.form_submit_button("Confirm & Save Profile Links", width="stretch")
            if save_clicked:
                li_clean = li_in.strip()
                gh_clean = gh_in.strip()
                if not re.match(r"^https?://(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?$", li_clean):
                    st.error("Invalid LinkedIn URL. Must match https://www.linkedin.com/in/<handle>")
                    st.session_state["links_confirmed"] = False
                elif not re.match(r"^https?://(?:www\.)?github\.com/[A-Za-z0-9_.-]+/?$", gh_clean):
                    st.error("Invalid GitHub URL. Must match https://github.com/<handle>")
                    st.session_state["links_confirmed"] = False
                elif not confirmed_chk:
                    st.error("Check the confirmation box to proceed.")
                    st.session_state["links_confirmed"] = False
                else:
                    st.session_state["override_linkedin_url"] = li_clean
                    st.session_state["override_github_url"] = gh_clean
                    st.session_state["links_confirmed"] = True
                    try:
                        disk_store = FactBankStore.load()
                        disk_store.static_profile["contact"]["linkedin_url"] = li_clean
                        disk_store.static_profile["contact"]["github_url"] = gh_clean
                        disk_store.save_static_profile()
                    except Exception:
                        pass
                    st.success("Profile links confirmed and saved!")
                    st.rerun()

    return (not missing) and bool(st.session_state.get("links_confirmed", False))


def render_header(store: FactBankStore) -> None:
    """Render top header bar."""
    col_title, col_meta = st.columns([3, 1])
    with col_title:
        st.markdown("## 📄 Personal ATS Resume Tailor V2")
        st.caption(
            f"**{store.static_profile['full_name']}** · "
            f"{store.static_profile.get('experience_years_display', '4.5 years')} verified · "
            f"{len(store.facts)} fact-bank entries · "
            f"{len(store.evidenced_skills_with_facts())} evidenced skills"
        )
    with col_meta:
        model_name = get_config_value("OPENAI_MODEL", "gpt-4.1")
        st.markdown(
            f"<div style='text-align:right; padding-top:8px; color:#555; font-size:0.85rem;'>"
            f"Model: <code>{model_name}</code></div>",
            unsafe_allow_html=True,
        )


def execute_tailoring(
    jd_text: str,
    company_name: str,
    target_role: str,
    page_size: Literal["Letter", "A4"],
    store: FactBankStore,
) -> Optional[TailoringRunResult]:
    """Run Stages A-G with live status feedback."""
    api_key = get_config_value("OPENAI_API_KEY", "")
    model = get_config_value("OPENAI_MODEL", "gpt-4.1")
    base_url = get_config_value("OPENAI_BASE_URL", "") or None
    use_responses = _parse_bool_flag(get_config_value("OPENAI_USE_RESPONSES_API", ""))

    if not api_key:
        st.error("Missing `OPENAI_API_KEY` in Streamlit Secrets or `.env`.")
        return None

    with st.status("Running V2 multi-stage truth-locked pipeline...", expanded=True) as status:
        st.write(f"🧠 **Stages A–E** — Analyzing JD, mapping fact bank, planning line budget, writing & verifying with `{model}`...")
        st.write("📐 **Stage F & G** — Rendering dynamic DOCX, checking 2-page PDF fit, and computing Match Report...")
        result = run_v2_pipeline(
            jd_text,
            store=store,
            api_key=api_key,
            model=model,
            base_url=base_url,
            use_responses_api=use_responses,
            company_name=company_name,
            target_role=target_role,
            page_size=page_size,
        )
        cov_pct = round(result.match_report.must_have_coverage * 100)
        status.update(
            label=(
                f"Complete — Must-Have Coverage: {cov_pct}% | "
                f"Verifier: {'PASSED' if result.verification_report.passed else 'FLAGGED'} | "
                f"Pages: {result.pdf_result.page_count or 'DOCX only'}"
            ),
            state="complete",
            expanded=False,
        )
    return result


def render_output_panel(result: TailoringRunResult, store: FactBankStore) -> None:
    """Render downloads, verification status, and V2 inspection tabs."""
    pdf_res = result.pdf_result
    report = result.match_report

    # Action bar
    c_pdf, c_docx, c_txt, c_rep = st.columns(4)
    with c_pdf:
        st.download_button(
            "⬇️ PDF",
            data=pdf_res.pdf_bytes,
            file_name=result.pdf_filename,
            mime="application/pdf",
            type="primary",
            disabled=not bool(pdf_res.pdf_bytes),
            width="stretch",
        )
    with c_docx:
        st.download_button(
            "📄 DOCX",
            data=pdf_res.docx_bytes,
            file_name=result.docx_filename,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            width="stretch",
        )
    with c_txt:
        st.download_button(
            "📝 TXT",
            data=pdf_res.plain_text,
            file_name=result.txt_filename,
            mime="text/plain",
            width="stretch",
        )
    with c_rep:
        st.download_button(
            "📊 Report.md",
            data=result.report_md_str,
            file_name="match_report.md",
            mime="text/markdown",
            width="stretch",
        )

    # Verification badge row
    if pdf_res.pdf_bytes:
        badge_ok = pdf_res.page_count <= 2 and pdf_res.ats_text_selectable and result.verification_report.passed
        fill_info = f" | Page 2 Fill: {pdf_res.page2_fill_pct:.0f}%" if pdf_res.page2_fill_pct is not None else ""
        links_info = f" | Links: {len(pdf_res.link_urls)}" if pdf_res.link_urls else ""
        msg = (
            f"Verified: {pdf_res.page_count} Pages{fill_info}{links_info} | ATS Selectable | "
            f"Font >= {pdf_res.min_font_pt}pt | Margins >= {pdf_res.min_margin_inches}in | "
            f"Verifier: {'PASSED' if result.verification_report.passed else 'ISSUES'}"
        )
        if badge_ok:
            st.success(msg)
        else:
            st.warning(msg)
    else:
        st.info(
            f"DOCX & TXT ready (LibreOffice absent locally for PDF) | "
            f"Font >= {pdf_res.min_font_pt}pt | Margins >= {pdf_res.min_margin_inches}in | "
            f"Verifier: {'PASSED' if result.verification_report.passed else 'ISSUES'}"
        )

    if pdf_res.layout_actions:
        st.caption("Layout actions: " + " → ".join(pdf_res.layout_actions))

    tab_prev, tab_match, tab_intake, tab_assist, tab_verify, tab_usage = st.tabs(
        [
            "📄 PDF Preview",
            "🎯 Match and Gaps",
            "🧩 Strengthen My Evidence",
            "💼 Application Assist & Prep",
            "🔍 Fact Traceability & Verifier",
            "📊 Usage & Logs",
        ]
    )

    with tab_prev:
        if pdf_res.page_images_png:
            mode = st.radio(
                "Layout",
                ["Side-by-Side", "Stacked"],
                horizontal=True,
                label_visibility="collapsed",
            )
            if mode == "Side-by-Side" and len(pdf_res.page_images_png) == 2:
                col1, col2 = st.columns(2)
                with col1:
                    st.image(pdf_res.page_images_png[0], caption=f"Page 1 ({pdf_res.chars_per_page[0]} chars)", width="stretch")
                with col2:
                    st.image(pdf_res.page_images_png[1], caption=f"Page 2 ({pdf_res.chars_per_page[1]} chars)", width="stretch")
            else:
                for i, im in enumerate(pdf_res.page_images_png):
                    st.image(im, caption=f"Page {i + 1} ({pdf_res.chars_per_page[i]} chars)", width="stretch")
        else:
            st.warning(pdf_res.adjustment_note or "LibreOffice unavailable locally; download DOCX/TXT above.")
        with st.expander("Plain-Text ATS Extraction (.txt preview)", expanded=False):
            st.text(pdf_res.plain_text)

    with tab_match:
        m1, m2, m3 = st.columns(3)
        m1.metric("Must-Have Coverage", f"{report.must_have_coverage * 100:.1f}%")
        m2.metric("Nice-to-Have Coverage", f"{report.nice_to_have_coverage * 100:.1f}%")
        m3.metric("First-Screen Visibility", f"{report.first_screen_score * 100:.1f}%")

        if report.years_gap_note:
            st.info(f"**Experience Gap Note (Honest Framing):** {report.years_gap_note}")

        if report.low_hit_top_phrases:
            st.warning(
                "Top JD phrases appearing <= 1 time: "
                + ", ".join(f"`{p}`" for p in report.low_hit_top_phrases)
            )

        st.markdown("#### Keyword Audit")
        hit_rows = [
            {
                "Phrase": kh.phrase,
                "Count": kh.count,
                "Sections": ", ".join(kh.sections) if kh.sections else "—",
                "Status": kh.status,
            }
            for kh in report.keyword_hits
        ]
        if hit_rows:
            st.dataframe(hit_rows, hide_index=True, width="stretch")

        c_gap, c_bridge = st.columns(2)
        with c_gap:
            st.markdown("#### Honest Gaps & Actions")
            for g in report.gap_list:
                st.markdown(f"- **`[{g.action_type}]`** **{g.requirement_text}**: {g.guidance}")
        with c_bridge:
            st.markdown("#### Allowed Honest Bridges Used")
            if not report.bridge_log:
                st.caption("Only direct evidence used.")
            for b in report.bridge_log:
                st.markdown(f"- {b}")

            st.markdown("#### Evidenced Skills -> Fact IDs")
            for sk, fids in report.skill_evidence_map.items():
                st.caption(f"**{sk}**: `{', '.join(fids)}`")

        st.download_button(
            "⬇️ Download report.json",
            data=result.report_json_str,
            file_name="match_report.json",
            mime="application/json",
        )

    with tab_intake:
        st.markdown("#### Strengthen My Evidence (Truthful Fact Bank Intake)")
        st.caption(
            "Answer only what you genuinely built in production. Verified answers are saved directly "
            "into `config/fact_bank.json` (`stated_by_candidate`) and unlocked for future runs."
        )
        questions = result.coverage_map.intake_questions
        if not questions:
            st.success("All core requirements are already covered by the fact bank.")
        for q in questions:
            with st.form(f"intake_form_{q.question_id}"):
                st.markdown(f"**{q.requirement_text}**")
                st.write(q.question)
                ans = st.text_area(
                    "Your verified concrete proof (tools, workflow, and any real metrics)",
                    key=f"ans_{q.question_id}",
                    placeholder="Leave blank if you do not have direct hands-on experience.",
                )
                skills_in = st.text_input(
                    "Confirmed skills to attach (comma-separated)",
                    value=", ".join(q.suggested_skills),
                    key=f"sk_{q.question_id}",
                )
                if st.form_submit_button("Save Evidence to Fact Bank"):
                    if not ans.strip():
                        st.warning("Provide concrete proof before saving, or leave excluded.")
                    else:
                        skills_list = [s.strip() for s in skills_in.split(",") if s.strip()]
                        new_fact = store.add_candidate_evidence_fact(
                            role_id=q.suggested_role_id,
                            project_id=q.suggested_project_id,
                            raw=ans.strip(),
                            skills=skills_list,
                            capabilities=q.suggested_capabilities,
                        )
                        st.success(f"Saved as `{new_fact.id}`! Click **Tailor Resume** to include it.")

    with tab_assist:
        assist = result.assist_outputs
        st.markdown("#### 1. Recruiter / LinkedIn Message (~120 words)")
        st.text_area("Copy Recruiter Note", value=assist.recruiter_message, height=130)

        st.markdown("#### 2. Cover-Note Paragraph (with Years-Gap Framing)")
        st.text_area("Copy Cover Note", value=assist.cover_note, height=110)

        st.markdown("#### 3. Top 5 Role/Company Talking Points")
        for tp in assist.talking_points:
            st.markdown(f"- {tp}")

        st.markdown("#### 4. Screening Q&As (Fact-Bank Sourced)")
        for i, qa in enumerate(assist.screening_qas, 1):
            with st.expander(f"Q{i}: {qa.question}", expanded=False):
                st.write(qa.answer)
                st.caption(f"Source Facts: `{', '.join(qa.source_fact_ids)}`")

        st.markdown("#### 5. Bullet-by-Bullet Interview Defense (STAR Skeletons)")
        for item in result.match_report.interview_prep:
            with st.expander(item.likely_question, expanded=False):
                st.caption(f"Bullet: {item.bullet_text}")
                st.text(item.star_answer_skeleton)
                if item.risk_note:
                    st.warning(item.risk_note)

    with tab_verify:
        vr = result.verification_report
        hard_v = [v for v in vr.violations if v.severity == "hard"]
        warn_v = [v for v in vr.violations if v.severity == "warning"]
        if vr.passed:
            st.success("Deterministic Verifier PASSED: 0 number, ontology, years, cert, or style violations.")
        else:
            st.error(f"Verifier caught {len(hard_v)} hard violation(s):")
            for v in hard_v:
                st.markdown(f"- `[{v.rule}]` **{v.location}**: {v.message}")
        if warn_v:
            st.warning(f"{len(warn_v)} wording-hygiene warning(s) for review:")
            for v in warn_v:
                st.markdown(f"- `[{v.rule}]` **{v.location}**: {v.message}")
        if vr.repaired_locations:
            st.info(f"Auto-repaired in Stage E: {', '.join(vr.repaired_locations)}")
        if vr.fell_back_to_raw_locations:
            st.warning(f"Fell back to raw fact text: {', '.join(vr.fell_back_to_raw_locations)}")

        st.markdown("#### Per-Sentence Fact Traceability")
        for d in result.diffs:
            st.markdown(f"**{d.section} · {d.slot_label}** — Facts: `{', '.join(d.source_fact_ids)}`")
            c_raw, c_tail = st.columns(2)
            with c_raw:
                st.caption("Master Fact(s)")
                st.info(d.original_facts_text)
            with c_tail:
                st.caption("Tailored Output")
                st.success(d.tailored_text)

    with tab_usage:
        u = result.usage
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Prompt Tokens", f"{u.prompt_tokens:,}")
        u2.metric("Completion Tokens", f"{u.completion_tokens:,}")
        u3.metric("Total Tokens", f"{u.total_tokens:,}")
        u4.metric("Est. Cost", f"${u.estimated_cost_usd:.5f}")
        if u.pricing_is_fallback:
            st.caption("⚠️ Cost uses fallback rate because model pricing is unlisted.")
        st.caption(f"Model: `{u.model}` · Total pipeline latency: `{u.latency_seconds:.2f}s`")
        if u.stage_logs:
            st.dataframe(
                [lg.model_dump() for lg in u.stage_logs],
                hide_index=True,
                width="stretch",
            )


def main() -> None:
    require_access_pin()
    store = get_active_store()
    render_header(store)
    st.divider()

    links_ok, missing_links = store.has_valid_profile_links()

    left_col, right_col = st.columns([1.0, 1.4], gap="large")

    with left_col:
        st.subheader("Target Job Description")
        links_confirmed_ok = render_profile_links_editor(store, missing_links)

        c1, c2, c3 = st.columns([1.1, 1.1, 0.8])
        with c1:
            company_name = st.text_input("Company (Optional)", placeholder="e.g., CIBC India")
        with c2:
            target_role = st.text_input("Role (Optional)", placeholder="e.g., Data Engineer")
        with c3:
            page_size = st.selectbox("Page Size", options=["Letter", "A4"], index=0)

        jd_text = st.text_area(
            "Paste Job Description",
            height=380,
            placeholder="Paste the complete Job Description here...",
        )
        if jd_text.strip():
            st.caption(f"JD length: {len(jd_text.strip()):,} characters")

        tailor_clicked = st.button(
            "✨ Tailor Resume",
            type="primary",
            disabled=not links_confirmed_ok,
            width="stretch",
        )

    with right_col:
        st.subheader("Tailored Output & Diagnostics")
        if tailor_clicked:
            try:
                res = execute_tailoring(jd_text, company_name, target_role, page_size, store)
                if res is not None:
                    st.session_state["v2_result"] = res
            except Exception as exc:
                st.error(f"Tailoring failed: {exc}")

        if "v2_result" in st.session_state:
            render_output_panel(st.session_state["v2_result"], store)
        else:
            st.info(
                "Enter your LinkedIn/GitHub URLs (if prompted), paste a Job Description on the left, "
                "and click **Tailor Resume** to run the multi-stage fact-locked pipeline."
            )
            with st.expander("Fact Bank & Unevidenced Skills Status", expanded=True):
                st.markdown(
                    f"- **Verified Fact Entries:** {len(store.facts)}\n"
                    f"- **Evidenced Skills:** {', '.join(sorted(store.evidenced_skills_with_facts().keys()))}\n"
                    f"- **Excluded Until Evidenced:** {', '.join(store.unevidenced_skill_names())}"
                )


if __name__ == "__main__":
    main()
