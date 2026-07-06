"""ColPali page encoder — converts PDF pages into patch embeddings.

ColPali (PaliGemma-based) turns each page image into a sequence of patch
embeddings. Query texts are encoded with the same model and matched to pages
via MaxSim scoring.

Requirements: colpali-engine>=0.3.1  (requirements-colpali.txt)
GPU (~8 GB VRAM) recommended; CPU fallback kicks in automatically.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class ColPaliEncoder:
    """Encodes page images and queries using colpali-engine."""

    def __init__(
        self,
        model_name: str = "vidore/colpali-v1.2",
        device: str = "cuda",
        cpu_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.cpu_fallback = cpu_fallback

        try:
            import torch
            from colpali_engine.models import ColPali, ColPaliProcessor

            if device == "cuda" and not torch.cuda.is_available():
                if cpu_fallback:
                    logger.warning(
                        "CUDA not found. ColPali will run on CPU (may be very slow)."
                    )
                    device = "cpu"
                else:
                    raise RuntimeError("CUDA required but not found.")

            self.device = device
            self._torch = torch

            logger.info(f"Loading ColPali: {model_name} ({device})")
            self._model = ColPali.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                device_map=device,
            ).eval()
            self._processor = ColPaliProcessor.from_pretrained(model_name)
            logger.info("ColPali loaded.")

        except ImportError:
            raise ImportError(
                "colpali-engine not installed.\n"
                "pip install colpali-engine  or\n"
                "pip install -r requirements-colpali.txt"
            )

    def encode_pages(
        self,
        image_paths: List[str],
        batch_size: int = 4,
    ):
        """Converts PDF page images into sequences of patch embeddings.

        Returns:
            List[Tensor] — each element is a tensor of shape (n_patches, dim)
        """
        from PIL import Image

        all_embeddings = []
        total = len(image_paths)

        for i in range(0, total, batch_size):
            batch_paths = image_paths[i : i + batch_size]
            if (i // batch_size) % 5 == 0:
                logger.info(f"  ColPali page encoding: {i}/{total}")

            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = self._processor.process_images(images).to(self.device)

            with self._torch.no_grad():
                embeddings = self._model(**inputs)

            for emb in embeddings:
                all_embeddings.append(emb.cpu())

        logger.info(f"ColPali: {len(all_embeddings)} pages encoded.")
        return all_embeddings

    def encode_query(self, query: str):
        """Converts a query text into a sequence of token embeddings.

        Returns:
            Tensor — of shape (n_query_tokens, dim)
        """
        inputs = self._processor.process_queries([query]).to(self.device)
        with self._torch.no_grad():
            embedding = self._model(**inputs)
        return embedding[0].cpu()

    def max_sim_score(self, query_emb, page_emb) -> float:
        """ColPali MaxSim late-interaction score.

        score = Σ_i max_j (q_i · p_j)
        """
        # query_emb: (n_q_tokens, dim)
        # page_emb:  (n_patches, dim)
        scores = self._torch.matmul(query_emb, page_emb.T)   # (n_q_tokens, n_patches)
        return float(scores.max(dim=1).values.sum())

    def save_page_embeddings(
        self,
        image_paths: List[str],
        output_path: str | Path,
        metadata_path: str | Path,
        batch_size: int = 4,
    ) -> None:
        """Saves page embeddings to disk."""
        import torch

        output_path = Path(output_path)
        metadata_path = Path(metadata_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        embeddings = self.encode_pages(image_paths, batch_size=batch_size)
        torch.save(embeddings, str(output_path))

        metadata = [
            {"page_num": i + 1, "image_path": str(p)}
            for i, p in enumerate(image_paths)
        ]
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"ColPali embeddings saved: {output_path}")

    @staticmethod
    def load_page_embeddings(output_path: str | Path):
        """Loads previously saved embeddings."""
        import torch
        embeddings = torch.load(str(output_path), map_location="cpu")
        logger.info(f"ColPali embeddings loaded: {output_path} ({len(embeddings)} pages)")
        return embeddings
