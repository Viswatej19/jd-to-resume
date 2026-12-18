"""Headless LibreOffice DOCX->PDF conversion, custom font registration, and PyMuPDF/DOCX layout checks."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

import fitz  # PyMuPDF
from lxml import etree

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FONTS_DIR = ROOT_DIR / "fonts"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"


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
        r"C:\Program Files\LibreOffice\program\soffice.com",
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.com",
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


def inspect_docx_layout_constraints(docx_path: Path) -> Tuple[float, float, float]:
    """Measure (min_font_pt, min_margin_inches, min_line_spacing) directly from DOCX XML."""
    with zipfile.ZipFile(docx_path, "r") as z:
        root = etree.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    assert body is not None

    font_pts: List[float] = []
    line_spacings: List[float] = []
    margins_in: List[float] = []

    for p in body.findall(W + "p"):
        p_text = "".join(t.text or "" for t in p.findall(f".//{W}t"))
        if not p_text.strip():
            continue
        ppr = p.find(W + "pPr")
        if ppr is not None:
            sp = ppr.find(W + "spacing")
            if sp is not None:
                line_val = sp.get(W + "line")
                line_rule = sp.get(W + "lineRule", "auto")
                if line_val and line_val.isdigit() and line_rule == "auto":
                    line_spacings.append(round(int(line_val) / 240.0, 3))
        for r in p.findall(f".//{W}r"):
            r_text = "".join(t.text or "" for t in r.findall(f".//{W}t"))
            if not r_text.strip():
                continue
            rpr = r.find(W + "rPr")
            if rpr is not None:
                sz = rpr.find(W + "sz")
                if sz is not None and sz.get(W + "val", "").isdigit():
                    font_pts.append(int(sz.get(W + "val")) / 2.0)

    sect_pr = body.find(W + "sectPr")
    if sect_pr is not None:
        pg_mar = sect_pr.find(W + "pgMar")
        if pg_mar is not None:
            for side in ("top", "bottom", "left", "right"):
                val = pg_mar.get(W + side)
                if val and val.isdigit():
                    margins_in.append(round(int(val) / 1440.0, 3))

    return (
        min(font_pts) if font_pts else 10.0,
        min(margins_in) if margins_in else 0.5,
        min(line_spacings) if line_spacings else 1.0,
    )


def compute_page_fill_pct(page: fitz.Page, margin_pt: float = 39.6) -> float:
    """Compute vertical content fill percentage (0-100) for a rendered PDF page."""
    blocks = [b for b in page.get_text("blocks") if str(b[4]).strip()]
    if not blocks:
        return 0.0
    max_y1 = max(float(b[3]) for b in blocks)
    usable_h = max(1.0, page.rect.height - (2.0 * margin_pt))
    filled_h = max(0.0, max_y1 - margin_pt)
    return round(min(100.0, (filled_h / usable_h) * 100.0), 1)


def inspect_and_render_pdf(
    pdf_path: Path,
    zoom: float = 2.0,
    margin_pt: float = 39.6,
) -> Tuple[int, bool, List[int], List[bytes], str, Optional[float], List[str]]:
    """Verify PDF page count, ATS text, page-2 fill %, link annotations, and render PNGs."""
    doc = fitz.open(str(pdf_path))
    try:
        page_count = len(doc)
        chars_per_page: List[int] = []
        page_images_png: List[bytes] = []
        extracted_pages: List[str] = []
        link_urls: List[str] = []
        matrix = fitz.Matrix(zoom, zoom)

        for page in doc:
            extracted = page.get_text("text").strip()
            extracted_pages.append(extracted)
            chars_per_page.append(len(extracted))
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            page_images_png.append(pix.tobytes("png"))
            for lk in page.get_links():
                uri = lk.get("uri")
                if uri and uri not in link_urls:
                    link_urls.append(uri)

        page2_fill_pct = compute_page_fill_pct(doc[1], margin_pt=margin_pt) if page_count >= 2 else None
        full_text = "\n\n".join(extracted_pages)
        has_garbled = "\ufffd" in full_text
        ats_selectable = (
            page_count > 0
            and not has_garbled
            and all(count > 20 for count in chars_per_page)
            and sum(chars_per_page) > 200
        )
        return (
            page_count,
            ats_selectable,
            chars_per_page,
            page_images_png,
            full_text,
            page2_fill_pct,
            link_urls,
        )
    finally:
        doc.close()
