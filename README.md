# Personal ATS Resume Tailor (V2)

A selection-optimized, truth-locked **Streamlit + Python + OpenAI** resume tailoring engine that converts a curated personal **Fact Bank** into a tailored 2-page ATS-safe DOCX, PDF, and plain-text resume without fabricating a single number, tool, or claim.

## V2 Architecture

```text
├── app.py                              # Streamlit UI (PIN gate, Profile Links gate, 6 inspection tabs)
├── packages.txt                        # Debian apt-get dependencies (LibreOffice + Carlito/Caladea/Liberation/DejaVu)
├── requirements.txt                    # Python dependencies
├── CHANGELOG.md                        # V2 upgrade summary
├── config/
│   ├── static_profile.json             # Locked profile, full LinkedIn/GitHub URLs, roles, dates, edu, certs
│   ├── fact_bank.json                  # Atomic verifiable facts with metrics, skills, capabilities & variants
│   └── skills_ontology.json            # Canonical skills, aliases & status (evidenced / bridge_only / unevidenced)
├── templates/
│   └── master_resume_template.docx     # Dynamic {%p for %} loop DOCX template (>=10pt Calibri, • bullets, hyperlinks)
├── resume_source/
│   ├── master_resume.docx              # Original source DOCX
│   └── master_resume.pdf               # Original 2-page visual baseline
├── src/
│   ├── schemas.py                      # Pydantic models across Stages A-G
│   ├── llm_client.py                   # OpenAI Structured Outputs client (explicit API mode, retries, redacted logs)
│   ├── fact_bank.py                    # Fact bank & ontology loader, integrity validator, Evidence Intake persistence
│   ├── jd_analyzer.py                  # Stage A: SHA-256 cached JD analyzer
│   ├── mapper.py                       # Stage B: Deterministic requirement-to-fact mapper & gap questions
│   ├── planner.py                      # Stage C: Line-budgeted fact selector, subproject reorderer, AI/project compressor
│   ├── writer.py                       # Stage D/E: Traceable writer + repair loop + raw-fact fallback
│   ├── verifier.py                     # Stage E: Deterministic number, years, ontology, cert & style verifier
│   ├── layout.py                       # Stage F: Content-first 2-page fit loop (font>=10pt, margin>=0.5in, line>=1.0)
│   ├── scoring.py                      # Stage G: Deterministic Match Report, STAR prep, Application Assist & exports
│   ├── doc_builder.py                  # Dynamic docxtpl rendering, real Word hyperlinks, and .txt export
│   ├── pdf_utils.py                    # Headless LibreOffice conversion, custom font registration, PyMuPDF checks
│   └── tailor.py                       # End-to-end V2 pipeline orchestrator
└── tests/
    ├── fixtures/                       # Reference CIBC Data Engineer & Agentic AI Engineer JDs
    ├── test_fact_bank.py               # Zero orphan numbers & skill-to-evidence integrity tests
    ├── test_verifier.py                # Deterministic truth & style guard tests
    ├── test_planner_budget.py          # Line budget & domain compression tests
    ├── test_layout_fit.py              # 20 randomized plans layout floor + LibreOffice 2-page check
    ├── test_ats_text.py                # Single-column XML, bullet, hyperlink & reading order tests
    ├── test_scoring.py                 # Deterministic CIBC coverage & V1-vs-V2 comparison tests
    ├── test_golden_pipeline.py         # Golden-file mocked end-to-end pipeline + CIBC acceptance criteria
    └── verify_pipeline.py              # Offline pipeline smoke check
```

## Configuration & Deployment

### Environment / Streamlit Secrets (`.streamlit/secrets.toml`)
```toml
OPENAI_API_KEY = "sk-your-openai-api-key"
OPENAI_MODEL = "gpt-6.2-sol"
APP_ACCESS_PIN = "choose-a-pin"
# Optional explicit endpoint override:
# OPENAI_USE_RESPONSES_API = "true"
```

### Profile Contact Links (Required Before Generation)
To prevent broken bare `linkedin.com | github.com` links, populate `contact.linkedin_url` and `contact.github_url` in `config/static_profile.json` or enter them directly in the Streamlit UI's **Profile Contact Links** panel when prompted.

### Local Run & Tests
```bash
pip install -r requirements.txt
python -m pytest tests/ -v
streamlit run app.py
```

- **LibreOffice (Required for DOCX → PDF):**
  - Linux/Streamlit Cloud: handled automatically via `packages.txt` (`libreoffice-writer`, `libreoffice-core`, `fonts-crosextra-carlito`, `fonts-crosextra-caladea`, `fonts-liberation`, `fonts-dejavu-core`).
  - macOS: `brew install --cask libreoffice`
  - Windows: install from `libreoffice.org` (app auto-detects `C:\Program Files\LibreOffice\program\soffice.exe`).
