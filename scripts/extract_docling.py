"""Docling + EasyOCR extraction → page cache.

Source PDF is an image-only deck (no usable text layer): tables/charts are
baked into images and the few text objects use broken subset fonts. So we
extract with Docling using *forced full-page OCR* (EasyOCR) at high DPI.

This runs in the ISOLATED ~/.venv_docling environment (Docling needs a newer
transformers that conflicts with the main retrieval venv). It writes the page
cache in the exact schema PDFLoader.load_pages() expects, so the main pipelines
(in ~/.venv_rag_eval) consume it unchanged via the cache-hit path — they never
import Docling.

Run:
    source ~/.venv_docling/bin/activate
    pip install docling easyocr pymupdf

    python scripts/extract_docling.py                  # all pages, scale 3.0
    python scripts/extract_docling.py --scale 2.0      # lower DPI (faster)
    python scripts/extract_docling.py --pages 2 8 33 34 # subset test (no full-cache overwrite)

After a full run, render page images in the MAIN venv for ColPali/vision:
    source ~/.venv_rag_eval/bin/activate
    python scripts/ingest.py --render-images
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = ROOT / "akbank_earnings_presentation_4q2025.pdf"
PAGES_DIR = ROOT / "data" / "processed" / "pages"
IMAGE_DIR = ROOT / "data" / "processed" / "images"
CACHE_PATH = PAGES_DIR / "_pages_cache.json"
MARKER_PATH = PAGES_DIR / ".extractor"


def build_converter(scale: float):
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, EasyOcrOptions

    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.do_table_structure = True
    opts.table_structure_options.do_cell_matching = True
    opts.images_scale = scale  # DPI multiplier (1.0 ~= 72 DPI); 3.0 ~= 216 DPI
    opts.ocr_options = EasyOcrOptions(force_full_page_ocr=True, lang=["en"])

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def extract_page(converter, src, idx: int) -> str:
    """Convert a single page (0-based idx) to Markdown via a temp 1-page PDF."""
    tmp = Path(f"/tmp/_docling_p{idx + 1:04d}.pdf")
    one = fitz.open()
    one.insert_pdf(src, from_page=idx, to_page=idx)
    one.save(tmp)
    one.close()
    try:
        result = converter.convert(str(tmp))
        return result.document.export_to_markdown().strip()
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Docling+EasyOCR page-cache extractor")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF))
    parser.add_argument("--scale", type=float, default=3.0, help="images_scale (DPI multiplier)")
    parser.add_argument("--pages", type=int, nargs="+", default=None,
                        help="1-based page subset (test mode; does NOT overwrite full cache)")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    src = fitz.open(str(pdf_path))
    total = len(src)
    full_run = args.pages is None
    page_nums = list(range(1, total + 1)) if full_run else sorted(args.pages)

    print(f"[extract_docling] {pdf_path.name}: {len(page_nums)} pages "
          f"(scale={args.scale}, EasyOCR full-page OCR){'' if full_run else ' [SUBSET TEST]'}")

    converter = build_converter(args.scale)

    pages_out = []
    t_start = time.time()
    for n in page_nums:
        t0 = time.time()
        try:
            text = extract_page(converter, src, n - 1)
        except Exception as e:  # noqa: BLE001
            print(f"  page {n}: FAILED ({type(e).__name__}: {e})")
            text = ""
        page_data = {
            "page_num": n,
            "text": text,
            "tables": [],  # tables are inline Markdown inside `text`
            "image_path": str(IMAGE_DIR / f"page_{n:04d}.png"),
            "char_count": len(text),
        }
        pages_out.append(page_data)

        # per-page json (schema-compatible: everything except `tables`)
        with open(PAGES_DIR / f"page_{n:04d}.json", "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in page_data.items() if k != "tables"}, f,
                      ensure_ascii=False, indent=2)
        print(f"  page {n}: {len(text)} chars in {time.time() - t0:.1f}s")

    src.close()

    if full_run:
        # back up the legacy pymupdf cache once, then write the authoritative cache + marker
        if CACHE_PATH.exists():
            bak = PAGES_DIR / "_pages_cache_pymupdf.bak.json"
            if not bak.exists():
                shutil.copy2(CACHE_PATH, bak)
                print(f"[extract_docling] backed up previous cache → {bak.name}")
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(pages_out, f, ensure_ascii=False, indent=2)
        MARKER_PATH.write_text(
            f"docling-easyocr\nscale={args.scale}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n",
            encoding="utf-8",
        )
        print(f"[extract_docling] wrote {CACHE_PATH.name} + marker; "
              f"{len(pages_out)} pages in {time.time() - t_start:.1f}s")
    else:
        sub = PAGES_DIR / "_pages_cache_subset.json"
        with open(sub, "w", encoding="utf-8") as f:
            json.dump(pages_out, f, ensure_ascii=False, indent=2)
        print(f"[extract_docling] SUBSET: wrote {sub.name} (full cache untouched). "
              "Run without --pages to build the real cache.")


if __name__ == "__main__":
    main()
