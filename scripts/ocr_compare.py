"""OCR engine comparison for Docling full-page OCR on the Akbank deck.

Builds a small sub-PDF of representative pages and runs Docling with
forced full-page OCR for each engine at a given rasterization scale.
Higher images_scale -> higher OCR DPI -> better recovery of small decimals.

Each engine is wrapped in try/except so a missing dependency (e.g. Tesseract
binary or the easyocr package) is reported without aborting the other arm.

Run:
    sudo apt install tesseract-ocr tesseract-ocr-eng     # for Tesseract path
    pip install docling easyocr                          # easyocr for the EasyOCR arm

    # default: both engines at scale 3.0
    python scripts/ocr_compare.py

    # try a different scale, or a single engine
    python scripts/ocr_compare.py --scale 2.0
    python scripts/ocr_compare.py --scale 3.0 --engines tesseract

Outputs (scale encoded in filename so runs don't overwrite):
    ocr_test_tesseract_s3.0.md
    ocr_test_easyocr_s3.0.md

Note: images_scale 1.0 ~= 72 DPI. So 2.0 ~= 144 DPI, 3.0 ~= 216 DPI
      (your ColPali pipeline renders at dpi=150, i.e. ~scale 2.08).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[1]
SRC_PDF = ROOT / "akbank_earnings_presentation_4q2025.pdf"

# 1-based pages: 2 = text/bullets, 8 = label-dense charts, 33 + 34 = image-only tables
TARGET_PAGES_1BASED = [2, 8, 33, 34]
TMP_PDF = Path("/tmp/ocr_sample.pdf")


def build_sample_pdf() -> None:
    src = fitz.open(SRC_PDF)
    out = fitz.open()
    for p in TARGET_PAGES_1BASED:
        out.insert_pdf(src, from_page=p - 1, to_page=p - 1)
    out.save(TMP_PDF)
    print(f"[setup] sample PDF written: {TMP_PDF} ({len(TARGET_PAGES_1BASED)} pages: {TARGET_PAGES_1BASED})")


def run_engine(engine: str, scale: float) -> None:
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        EasyOcrOptions,
        TesseractCliOcrOptions,
    )

    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.do_table_structure = True
    opts.table_structure_options.do_cell_matching = True
    opts.images_scale = scale  # rasterization DPI multiplier for full-page OCR

    if engine == "tesseract":
        opts.ocr_options = TesseractCliOcrOptions(force_full_page_ocr=True, lang=["eng"])
    elif engine == "easyocr":
        opts.ocr_options = EasyOcrOptions(force_full_page_ocr=True, lang=["en"])
    else:
        raise ValueError(engine)

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )

    t0 = time.time()
    result = converter.convert(str(TMP_PDF))
    elapsed = time.time() - t0

    md = result.document.export_to_markdown()
    out_path = ROOT / f"ocr_test_{engine}_s{scale}.md"
    out_path.write_text(md, encoding="utf-8")

    n_tables = sum(1 for _ in result.document.tables) if hasattr(result.document, "tables") else "?"
    print(f"[{engine}@s{scale}] OK in {elapsed:.1f}s | tables: {n_tables} | {len(md)} chars → {out_path.name}")
    print(f"[{engine}@s{scale}] --- first 600 chars ---\n{md[:600]}\n[{engine}@s{scale}] --- end preview ---\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Docling OCR engine/scale comparison")
    parser.add_argument("--scale", type=float, default=3.0, help="images_scale (DPI multiplier); ~2.0-3.0 recommended")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["tesseract", "easyocr"],
        choices=["tesseract", "easyocr"],
        help="which OCR engines to run",
    )
    args = parser.parse_args()

    if not SRC_PDF.exists():
        raise SystemExit(f"Source PDF not found: {SRC_PDF}")
    build_sample_pdf()

    for engine in args.engines:
        print(f"\n===== Engine: {engine} (scale={args.scale}) =====")
        try:
            run_engine(engine, args.scale)
        except Exception as e:  # noqa: BLE001
            print(f"[{engine}] FAILED: {type(e).__name__}: {e}")
            if engine == "easyocr":
                print("[easyocr] install with: pip install easyocr")

    print(f"\nDone (scale={args.scale}). Compare the ocr_test_*_s{args.scale}.md files — "
          "focus on pages 33/34: decimals (e.g. 2.4 not 24) and narrow QoQ/YoY columns.")


if __name__ == "__main__":
    main()
