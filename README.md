# Personal ATS Resume Tailor

A fast, autonomous, 100% Python **Streamlit** application that tailors your 2-page master `.docx` resume (`resume_source/master_resume.docx`) to any pasted Job Description (JD) using OpenAI Structured Outputs, preserves exact Word XML styling via `docxtpl`, converts to an ATS-friendly PDF via headless LibreOffice (`soffice`), and verifies a strict **2-page lock** with `pymupdf`.

## Architecture & Project Structure

```text
├── app.py                              # Streamlit UI (PIN gate, JD input, PDF preview, ATS report, Diff, Usage)
├── packages.txt                        # Debian apt-get dependencies for Streamlit Community Cloud (LibreOffice + fonts)
├── requirements.txt                    # Python dependencies
├── .streamlit/
│   ├── config.toml                     # Light theme & headless server configuration
│   └── secrets.toml.example            # Template for OPENAI_API_KEY, OPENAI_MODEL, APP_ACCESS_PIN
├── config/
│   ├── static_profile.json             # Hardcoded immutable profile data (name, contact, roles, dates, edu, certs)
│   └── master_mutable_content.json     # Mutable summary, achievements, skills, experience & project bullets + char counts
├── templates/
│   └── master_resume_template.docx     # Master DOCX with Jinja2/docxtpl tags ONLY for mutable slots
├── resume_source/
│   ├── master_resume.docx              # Master source DOCX (Calibri, Letter, 0.55"x0.75" margins)
│   └── master_resume.pdf               # Visual 2-page ground truth
├── fonts/                              # Optional custom .ttf/.otf font files registered automatically on Linux/macOS
└── src/
    ├── schemas.py                      # Strict Pydantic schemas enforcing exact slot counts & ATS report fields
    ├── tailor.py                       # Minimal-token OpenAI Structured Outputs + 3-tier anti-hallucination prompt
    ├── doc_builder.py                  # docxtpl injection, RichText bold formatting, & spacing auto-safeguard
    └── pdf_utils.py                    # Headless LibreOffice subprocess runner, font registration, & PyMuPDF verifier
```

## Font Detection & Custom Font Setup

Inspecting `resume_source/master_resume.docx` and `resume_source/master_resume.pdf` detected:
- **Primary font:** `Calibri` (regular, bold, italic)
- **Symbol / math fallback:** `Cambria Math` (for `▸` and `→`)

On **Streamlit Community Cloud (Debian Linux)**, `packages.txt` automatically installs:
- `fonts-crosextra-carlito` (exact metric-compatible replacement for **Calibri**)
- `fonts-crosextra-caladea` (exact metric-compatible replacement for **Cambria**)
- `fonts-liberation` and `fonts-dejavu-core` (for Unicode symbols like `▸` and `→`)

### Adding Custom `.ttf` / `.otf` Fonts (If Needed)
If you ever update the template to use a custom or Google Font not included in `packages.txt`:
1. Place the font's `.ttf` or `.otf` files inside the `/fonts/` directory at the repository root.
2. On POSIX hosts (Linux / Streamlit Cloud / macOS), `src/pdf_utils.py` (`ensure_custom_fonts_registered`) automatically copies any `.ttf`/`.otf` files from `/fonts/` into `~/.local/share/fonts/ats_resume_fonts` and refreshes `fc-cache -f` before invoking LibreOffice.
3. Alternatively, set `FONTCONFIG_PATH` to a directory containing a `fonts.conf` pointing to `/fonts/` (ensure it also includes system `/etc/fonts/conf.d` so metric-compatible system fonts remain available).

---

## Local Setup & Run Instructions

### 1. Install LibreOffice (Required for DOCX → PDF)
Do **not** install `docx2pdf` or `unoconv`—this app calls LibreOffice (`soffice`) directly via `subprocess.run`.

- **macOS (Homebrew):**
  ```bash
  brew install --cask libreoffice
  ```
  *(If not on `PATH`, the app automatically checks `/Applications/LibreOffice.app/Contents/MacOS/soffice`.)*

- **Ubuntu / Debian Linux:**
  ```bash
  sudo apt-get update
  sudo apt-get install -y libreoffice-writer libreoffice-core fonts-liberation fonts-crosextra-carlito fonts-crosextra-caladea fonts-dejavu-core
  ```

- **Windows:**
  1. Download and install LibreOffice from [https://www.libreoffice.org/download/download-libreoffice/](https://www.libreoffice.org/download/download-libreoffice/) (or run `winget install TheDocumentFoundation.LibreOffice` / `choco install libreoffice-fresh` in an elevated terminal).
  2. The app automatically checks `soffice` on `PATH`, `C:\Program Files\LibreOffice\program\soffice.exe`, and `C:\Program Files (x86)\LibreOffice\program\soffice.exe` (or you can set `LIBREOFFICE_PATH`).

### 2. Install Python Dependencies
```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Configure Secrets / Environment Variables
Either create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example`:
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```
Or create a `.env` file at the repository root:
```env
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_MODEL=gpt-4.1
APP_ACCESS_PIN=1234
```
*(Leave `APP_ACCESS_PIN` unset or empty locally if you want to skip the PIN screen during local development.)*

### 4. Run the App Locally
```bash
streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (`.gitignore` already excludes `.env` and `.streamlit/secrets.toml` so secrets are never committed).
   - Make sure `packages.txt`, `requirements.txt`, `.streamlit/config.toml`, `config/`, and `templates/master_resume_template.docx` are included in the repo.
2. Go to [https://share.streamlit.io/](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and paste your secrets in TOML format:
   ```toml
   OPENAI_API_KEY = "sk-your-openai-api-key"
   OPENAI_MODEL = "gpt-4.1"
   APP_ACCESS_PIN = "choose-a-strong-pin"
   ```
5. Click **Deploy!**. Streamlit Community Cloud will automatically read `packages.txt` (`apt-get` LibreOffice + Carlito/Caladea/Liberation/DejaVu fonts) and `requirements.txt`, then launch the app.

---

## Key Safeguards Built In

- **Zero Hallucination (3-Tier Grounding):**
  - *Tier 1:* Mirrors JD keywords already supported in your master resume.
  - *Tier 2:* Truthfully bridges semantic equivalents (e.g., Databricks ↔ unified analytics platform).
  - *Tier 3:* Explicitly excludes unevidenced skills and logs them in the **ATS Keyword Report** tab with a 1-line reason.
- **2-Page Layout Lock:**
  - Enforced by exact slot counts in the Pydantic schema (`src/schemas.py`), per-slot `±5%` (summary) and `±8%` (skills/bullets) target character guidance, and an automated `python-docx` + LibreOffice spacing micro-adjustment loop (`src/pdf_utils.py`) if line wrapping ever pushes onto Page 3.
- **Concurrency-Safe LibreOffice Execution:**
  - Every PDF conversion runs inside an isolated `tempfile.TemporaryDirectory()` with a unique `-env:UserInstallation=file://...` profile URI so repeated or concurrent runs never lock LibreOffice.
