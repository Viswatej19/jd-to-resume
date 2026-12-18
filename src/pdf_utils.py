"""Headless LibreOffice DOCX->PDF conversion, custom font registration, and PyMuPDF inspection."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import fitz  # PyMuPDF

from src.doc_builder import tighten_docx_spacing
from src.schemas import PDFVerificationResult

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FONTS_DIR = ROOT_DIR / "fonts"


class LibreOfficeNotFoundError(RuntimeError):
    """Raised when the LibreOffice `soffice` binary cannot be located."""


def ensure_custom_fonts_registered(fonts_dir: Path = DEFAULT_FONTS_DIR) -> None:
    """Register any custom .ttf/.otf files placed in /fonts/ for Fontconfig / LibreOffice."""
    if not fonts_dir.exists():
        return
    font_files = [
        p
        for p in fonts_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".ttc"}
    ]
    if not font_files:
        return

    if os.name == "posix":
        local_fonts = Path.home() / ".local" / "share" / "fonts" / "ats_resume_fonts"
        local_fonts.mkdir(parents=True, exist_ok=True)
        changed = False
        for src in font_files:
            dst = local_fonts / src.name
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
                changed = True
        if changed:
            fc_cache = shutil.which("fc-cache")
            if fc_cache:
                subprocess.run([fc_cache, "-f", str(local_fonts)], check=False)


def find_libreoffice_binary() -> str:
    """Locate the LibreOffice `soffice` binary across Linux, macOS, and Windows."""
    env_path = os.getenv("LIBREOFFICE_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return env_path

    for candidate in ("soffice", "libreoffice"):
        found = shutil.which(candidate)
        if found:
            return found

    known_paths = [
        "/usr/bin/soffice",
        "/usr/bin/libreoffice",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    ]
    for path_str in known_paths:
        if Path(path_str).is_file():
            return path_str

    raise LibreOfficeNotFoundError(
        "LibreOffice (`soffice`) was not found on this machine. "
        "Install LibreOffice (e.g. `apt install libreoffice-writer` on Linux, "
        "`brew install --cask libreoffice` on macOS, or download from libreoffice.org on Windows) "
        "or deploy on Streamlit Community Cloud using packages.txt."
    )


def convert_docx_to_pdf_libreoffice(
    docx_path: Path,
    out_dir: Path,
    soffice_bin: Optional[str] = None,
    timeout_seconds: int = 60,
) -> Path:
    """Convert DOCX -> PDF via headless LibreOffice with an isolated per-run user profile."""
    ensure_custom_fonts_registered()
    binary = soffice_bin or find_libreoffice_binary()
    docx_path = Path(docx_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lo_profile_") as profile_dir:
        profile_uri = Path(profile_dir).resolve().as_uri()
        cmd = [
            binary,
            "--headless",
            "--nologo",
            "--nofirststartwizard",
            f"-env:UserInstallation={profile_uri}",
            "--convert-to",
            "pdf",
            "--outdir",
            str(out_dir),
            str(docx_path),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"LibreOffice conversion failed (exit {proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )

    pdf_path = out_dir / f"{docx_path.stem}.pdf"
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(
            f"LibreOffice did not produce a valid PDF at {pdf_path}. "
            f"Stdout: {proc.stdout.strip()} Stderr: {proc.stderr.strip()}"
        )
    return pdf_path


def inspect_and_render_pdf(
    pdf_path: Path,
    zoom: float = 2.0,
) -> Tuple[int, bool, List[int], List[bytes]]:
    """Verify PDF page count, ATS text selectability, and render PNG previews via PyMuPDF."""
    doc = fitz.open(str(pdf_path))
    try:
        page_count = len(doc)
        chars_per_page: List[int] = []
        page_images_png: List[bytes] = []
        matrix = fitz.Matrix(zoom, zoom)

        for page in doc:
            extracted = page.get_text("text").strip()
            chars_per_page.append(len(extracted))
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            page_images_png.append(pix.tobytes("png"))

        ats_selectable = (
            page_count > 0
            and all(count > 20 for count in chars_per_page)
            and sum(chars_per_page) > 200
        )
        return page_count, ats_selectable, chars_per_page, page_images_png
    finally:
        doc.close()


def convert_docx_bytes_to_verified_pdf(
    docx_bytes: bytes,
    target_pages: int = 2,
    zoom: float = 2.0,
) -> PDFVerificationResult:
    """Convert DOCX bytes -> verified PDF inside TemporaryDirectory with 2-page auto-safeguard."""
    soffice_bin = find_libreoffice_binary()

    with tempfile.TemporaryDirectory(prefix="ats_resume_") as tmp_str:
        tmp_dir = Path(tmp_str)
        docx_path = tmp_dir / "tailored_resume.docx"
        pdf_out_dir = tmp_dir / "pdf_out"

        docx_path.write_bytes(docx_bytes)
        pdf_path = convert_docx_to_pdf_libreoffice(
            docx_path=docx_path,
            out_dir=pdf_out_dir,
            soffice_bin=soffice_bin,
        )
        page_count, ats_selectable, chars_per_page, images = inspect_and_render_pdf(
            pdf_path, zoom=zoom
        )

        applied_step = 0
        adjustment_note: Optional[str] = None

        # Automated 2-Page Safeguard: micro-adjust spacing if content wrapped onto page 3
        for step in range(1, 5):
            if page_count <= target_pages:
                break
            docx_path.write_bytes(docx_bytes)
            note = tighten_docx_spacing(docx_path, step=step)
            pdf_path.unlink(missing_ok=True)
            pdf_path = convert_docx_to_pdf_libreoffice(
                docx_path=docx_path,
                out_dir=pdf_out_dir,
                soffice_bin=soffice_bin,
            )
            page_count, ats_selectable, chars_per_page, images = inspect_and_render_pdf(
                pdf_path, zoom=zoom
            )
            applied_step = step
            adjustment_note = note

        final_pdf_bytes = pdf_path.read_bytes()
        final_docx_bytes = docx_path.read_bytes()

        return PDFVerificationResult(
            pdf_bytes=final_pdf_bytes,
            docx_bytes=final_docx_bytes,
            page_count=page_count,
            ats_text_selectable=ats_selectable,
            chars_per_page=chars_per_page,
            page_images_png=images,
            spacing_adjustment_step=applied_step,
            adjustment_note=adjustment_note,
        )
