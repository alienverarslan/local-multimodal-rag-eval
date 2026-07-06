"""PDF loader: pdfplumber (text/tables) + pymupdf (image rendering)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)

# "Real" character count — symbols/placeholders ("‣", "๏") are not counted.
_REAL_CHAR_RE = re.compile(r"[A-Za-z0-9ÇĞİÖŞÜçğıöşü]")


class PDFLoader:
    """Loads the Akbank annual report page by page.

    For each page it returns the following structure::

        {
            "page_num": int,        # 1-based
            "text": str,            # raw text
            "tables": List[List],   # tables extracted with pdfplumber
            "image_path": str,      # rendered PNG path (for ColPali)
            "char_count": int,
        }
    """

    def __init__(
        self,
        pdf_path: str | Path,
        image_dir: str | Path = "data/processed/images",
        pages_dir: str | Path = "data/processed/pages",
        dpi: int = 150,
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.image_dir = Path(image_dir)
        self.pages_dir = Path(pages_dir)
        self.dpi = dpi

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")

        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.pages_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Text extraction
    # ------------------------------------------------------------------

    def load_pages(self, force: bool = False) -> List[Dict[str, Any]]:
        """Loads all pages. If a cache exists and force=False, does not reprocess."""
        cache_path = self.pages_dir / "_pages_cache.json"

        # The Docling/EasyOCR cache is authoritative: it is produced by
        # scripts/extract_docling.py in a separate venv. pymupdf must NOT
        # overwrite this cache — so if the marker exists, force is ignored and
        # the cache is read.
        marker_path = self.pages_dir / ".extractor"
        if marker_path.exists():
            if not cache_path.exists():
                raise FileNotFoundError(
                    "Docling marker ('.extractor') exists but _pages_cache.json is missing. "
                    "First run scripts/extract_docling.py inside ~/.venv_docling."
                )
            if force:
                logger.info(
                    "Docling cache present — force ignored. To re-extract, "
                    "use scripts/extract_docling.py."
                )
            else:
                logger.info("Page cache found (docling), reloading.")
            with open(cache_path, encoding="utf-8") as f:
                return json.load(f)

        if cache_path.exists() and not force:
            logger.info("Page cache found, reloading.")
            with open(cache_path, encoding="utf-8") as f:
                return json.load(f)

        logger.info(f"Processing PDF: {self.pdf_path}")
        pages = self._extract_pages()

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=2)

        logger.info(f"{len(pages)} pages processed and cached.")
        return pages

    def _extract_pages(self) -> List[Dict[str, Any]]:
        """Text extraction: pymupdf (fitz) primary, tesseract OCR as a fallback
        for low-text pages. pdfplumber is used optionally for tables only."""
        try:
            import fitz  # pymupdf
        except ImportError:
            raise ImportError("pymupdf not installed: pip install pymupdf")

        try:
            import pdfplumber
            plumber_pdf = pdfplumber.open(str(self.pdf_path))
        except Exception as e:
            logger.warning(f"pdfplumber table extraction disabled: {e}")
            plumber_pdf = None

        doc = fitz.open(str(self.pdf_path))
        total = len(doc)
        pages: List[Dict[str, Any]] = []

        for i in range(total):
            if (i + 1) % 20 == 0:
                logger.info(f"  Processing page {i + 1}/{total}...")

            page = doc[i]
            text = (page.get_text("text") or "").strip()

            # Look at the "real" character count — bullet/symbol-heavy text comes out < 100.
            real_chars = len(_REAL_CHAR_RE.findall(text))
            if real_chars < 100:
                ocr_text = self._ocr_page(page)
                if ocr_text and len(_REAL_CHAR_RE.findall(ocr_text)) > real_chars:
                    logger.info(
                        f"  Page {i + 1}: fitz text insufficient ({real_chars} chars), "
                        f"used OCR."
                    )
                    text = ocr_text

            # Add tables via pdfplumber (if available)
            tables: List[Any] = []
            if plumber_pdf is not None and i < len(plumber_pdf.pages):
                try:
                    tables = plumber_pdf.pages[i].extract_tables() or []
                except Exception:
                    tables = []

            table_texts: List[str] = []
            for table in tables:
                rows = [
                    " | ".join(str(cell) if cell else "" for cell in row)
                    for row in table
                    if row
                ]
                table_texts.append("\n".join(rows))
            if table_texts:
                text = text + "\n\n" + "\n\n".join(table_texts)

            text = text.strip()
            page_data: Dict[str, Any] = {
                "page_num": i + 1,
                "text": text,
                "tables": tables,
                "image_path": "",
                "char_count": len(text),
            }
            pages.append(page_data)

            page_file = self.pages_dir / f"page_{i + 1:04d}.json"
            with open(page_file, "w", encoding="utf-8") as f:
                save_data = {k: v for k, v in page_data.items() if k != "tables"}
                json.dump(save_data, f, ensure_ascii=False, indent=2)

        doc.close()
        if plumber_pdf is not None:
            plumber_pdf.close()
        return pages

    def _ocr_page(self, fitz_page: Any) -> str:
        """OCRs a fitz page into text. Returns empty if tesseract is unavailable."""
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            logger.warning(
                "OCR fallback unavailable (pytesseract/Pillow not installed). "
                "Install: pip install pytesseract pillow  (+ tesseract-ocr on the system)"
            )
            return ""

        import io
        try:
            import fitz  # noqa: F401
            mat_dpi = 300
            import fitz as _f
            pix = fitz_page.get_pixmap(matrix=_f.Matrix(mat_dpi / 72, mat_dpi / 72))
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            return pytesseract.image_to_string(img, lang="tur+eng") or ""
        except Exception as e:
            logger.warning(f"OCR failed: {e}")
            return ""

    def extract_full_text(self) -> str:
        """Concatenated text of all pages."""
        pages = self.load_pages()
        return "\n\n--- Page End ---\n\n".join(
            f"[Page {p['page_num']}]\n{p['text']}" for p in pages if p["text"]
        )

    # ------------------------------------------------------------------
    # Image rendering (for ColPali)
    # ------------------------------------------------------------------

    def render_pages_as_images(self, force: bool = False) -> List[str]:
        """Renders each page as a PNG. Skips existing files.

        Returns:
            A list of PNG file paths (in page_num order).
        """
        try:
            import fitz  # pymupdf
        except ImportError:
            raise ImportError("pymupdf not installed: pip install pymupdf")

        logger.info(f"Rendering PDF pages at {self.dpi} DPI...")
        doc = fitz.open(str(self.pdf_path))
        image_paths: List[str] = []
        mat = fitz.Matrix(self.dpi / 72, self.dpi / 72)

        for i, page in enumerate(doc, start=1):
            img_path = self.image_dir / f"page_{i:04d}.png"
            if not img_path.exists() or force:
                pix = page.get_pixmap(matrix=mat)
                pix.save(str(img_path))
            image_paths.append(str(img_path))

        doc.close()
        logger.info(f"{len(image_paths)} page images ready.")
        return image_paths

    def get_page_image_paths(self) -> List[str]:
        """Returns existing PNG files in order."""
        paths = sorted(self.image_dir.glob("page_*.png"))
        return [str(p) for p in paths]
