"""CLI: automatically build a QA dataset from a PDF.

Usage:
    python scripts/generate_qa.py
    python scripts/generate_qa.py --n 100
    python scripts/generate_qa.py --config configs/default.yaml
    python scripts/generate_qa.py --output data/qa_dataset/custom_qa.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.core.llm_client import build_llm_client
from rag_eval.core.pdf_loader import PDFLoader
from rag_eval.qa_generation.generator import QAGenerator
from rag_eval.qa_generation.validator import QAValidator
from rag_eval.utils.config import load_config
from rag_eval.utils.logging import get_logger

logger = get_logger("generate_qa")


def main() -> None:
    parser = argparse.ArgumentParser(description="QA dataset generator")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n", type=int, default=None, help="Number of questions to generate")
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL file (default: data/qa_dataset/qa_filtered.jsonl)",
    )
    parser.add_argument(
        "--no-validate", action="store_true", help="Skip the quality filter"
    )
    parser.add_argument(
        "--force-reload",
        action="store_true",
        help="Ignore the page cache and re-extract the PDF from scratch",
    )
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = load_config(config_path)

    qa_cfg = config.get("qa_generation", {})
    llm_cfg = qa_cfg.get("llm", config.get("llm", {}))
    n_questions = args.n or qa_cfg.get("n_questions", 50)

    # Load the PDF
    pdf_path = ROOT / config["document"]["path"]
    loader = PDFLoader(
        pdf_path=pdf_path,
        image_dir=ROOT / "data" / "processed" / "images",
        pages_dir=ROOT / "data" / "processed" / "pages",
    )
    pages = loader.load_pages(force=args.force_reload)
    logger.info(f"PDF loaded: {len(pages)} pages")

    # LLM
    llm = build_llm_client(llm_cfg)

    # QA generation
    raw_path = ROOT / "data" / "qa_dataset" / "qa_raw.jsonl"
    generator = QAGenerator(llm=llm, config=qa_cfg)
    qa_pairs = generator.generate_from_pages(
        pages=pages,
        n_total=n_questions,
        output_path=raw_path,
    )

    # Quality filter
    if not args.no_validate:
        validator = QAValidator()
        qa_pairs = validator.validate(qa_pairs)

    # Output path
    out_path = Path(args.output) if args.output else ROOT / "data" / "qa_dataset" / "qa_filtered.jsonl"
    QAGenerator._save(qa_pairs, out_path)

    logger.info(f"\nResult: {len(qa_pairs)} QA pairs -> {out_path}")
    logger.info("First 3 examples:")
    for pair in qa_pairs[:3]:
        logger.info(f"  Q: {pair.question}")
        logger.info(f"  A: {pair.ground_truth[:100]}...")


if __name__ == "__main__":
    main()
