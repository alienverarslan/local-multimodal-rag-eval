"""CLI: process the PDF and build indexes for all (or selected) pipelines.

Usage:
    python scripts/ingest.py
    python scripts/ingest.py --pipeline naive_rag hybrid_rag
    python scripts/ingest.py --render-images        # render PNGs for ColPali
    python scripts/ingest.py --force                # rebuild existing indexes
    python scripts/ingest.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add the project root to the Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_eval.core.pdf_loader import PDFLoader
from rag_eval.utils.config import load_config
from rag_eval.utils.logging import get_logger

logger = get_logger("ingest")

PIPELINE_CLASSES = {
    "naive_rag": ("rag_eval.pipelines.naive_rag", "NaiveRAGPipeline"),
    "hybrid_rag": ("rag_eval.pipelines.hybrid_rag", "HybridRAGPipeline"),
    "hybrid_colbert_rag": ("rag_eval.pipelines.hybrid_colbert_rag", "HybridColBERTRAGPipeline"),
    "graph_rag_v4": ("rag_eval.pipelines.graph_rag_v4", "GraphRAGV4Pipeline"),
    "colpali_rag": ("rag_eval.pipelines.colpali_rag", "ColPaliRAGPipeline"),
}


def import_pipeline(module_path: str, class_name: str):
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG pipeline indexing")
    parser.add_argument(
        "--config", default="configs/default.yaml", help="Configuration file"
    )
    parser.add_argument(
        "--pipeline",
        nargs="+",
        choices=list(PIPELINE_CLASSES.keys()) + ["all"],
        default=["all"],
        help="Pipelines to index",
    )
    parser.add_argument(
        "--render-images",
        action="store_true",
        help="Render PDF pages as PNG (required for ColPali)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild existing indexes",
    )
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = load_config(config_path)

    pdf_path = ROOT / config["document"]["path"]
    image_dir = ROOT / "data" / "processed" / "images"
    pages_dir = ROOT / "data" / "processed" / "pages"

    # PDF loading
    loader = PDFLoader(
        pdf_path=pdf_path,
        image_dir=image_dir,
        pages_dir=pages_dir,
        dpi=config.get("colpali", {}).get("dpi", 150),
    )
    pages = loader.load_pages(force=args.force)
    logger.info(f"PDF loaded: {len(pages)} pages")

    # PNG render (for ColPali)
    if args.render_images or _colpali_enabled(config, args):
        logger.info("Rendering page images...")
        loader.render_pages_as_images(force=args.force)

    # Pipeline selection
    pipeline_names = (
        [k for k, v in config.get("pipelines", {}).items() if v.get("enabled", True)]
        if "all" in args.pipeline
        else args.pipeline
    )

    logger.info(f"Pipelines to index: {pipeline_names}")

    for name in pipeline_names:
        if name not in PIPELINE_CLASSES:
            logger.warning(f"Unknown pipeline: {name}, skipping.")
            continue

        module_path, class_name = PIPELINE_CLASSES[name]
        try:
            PipelineClass = import_pipeline(module_path, class_name)
            pipeline = PipelineClass(config=config, base_dir=ROOT)

            if pipeline.is_indexed() and not args.force:
                logger.info(f"[{name}] Index already exists. You can rebuild it with --force.")
                continue

            logger.info(f"\n{'='*50}")
            logger.info(f"Indexing pipeline: {name}")
            logger.info(f"{'='*50}")
            pipeline.ingest(pages, force=args.force)

        except ImportError as e:
            logger.error(f"[{name}] Required package missing: {e}")
        except Exception as e:
            logger.error(f"[{name}] Error: {e}", exc_info=True)

    logger.info("\nIndexing complete.")


def _colpali_enabled(config: dict, args) -> bool:
    """Is the ColPali pipeline enabled?"""
    if "colpali_rag" in args.pipeline or "all" in args.pipeline:
        return config.get("pipelines", {}).get("colpali_rag", {}).get("enabled", True)
    return False


if __name__ == "__main__":
    main()
