"""ColPali MaxSim page search engine."""
from __future__ import annotations

from typing import Any, Dict, List

from rag_eval.core.schema import Chunk, RetrievedChunk
from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


class ColPaliRetriever:
    """Finds the most relevant PDF pages via ColPali MaxSim score."""

    def __init__(
        self,
        encoder,                        # ColPaliEncoder
        page_embeddings: List[Any],     # each element is an (n_patches, dim) tensor
        page_metadata: List[Dict],      # [{"page_num": N, "image_path": "..."}]
        pages_text: List[Dict],         # output of PDFLoader.load_pages()
    ) -> None:
        self.encoder = encoder
        self.page_embeddings = page_embeddings
        self.page_metadata = page_metadata
        self.pages_text = pages_text
        # page_num -> page_text fast lookup
        self._page_text_map: Dict[int, str] = {
            p["page_num"]: p["text"] for p in pages_text
        }

    def search(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        """Returns the most relevant top_k pages for the query.

        Returns:
            A list of RetrievedChunks — each chunk's text is the full page text.
        """
        query_emb = self.encoder.encode_query(query)

        # Compute scores for all pages
        scores: List[float] = []
        for page_emb in self.page_embeddings:
            score = self.encoder.max_sim_score(query_emb, page_emb)
            scores.append(score)

        # Select the best top_k pages
        indexed = sorted(enumerate(scores), key=lambda x: -x[1])[:top_k]

        results: List[RetrievedChunk] = []
        for idx, score in indexed:
            meta = self.page_metadata[idx]
            page_num = meta["page_num"]
            text = self._page_text_map.get(page_num, "")

            chunk = Chunk(
                chunk_id=f"colpali_page_{page_num:04d}",
                text=text,
                page_num=page_num,
                char_start=0,
                char_end=len(text),
                metadata={
                    "strategy": "colpali_page",
                    "image_path": meta.get("image_path", ""),
                },
            )
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(score),
                    retrieval_scores={"colpali_maxsim": float(score)},
                )
            )

        return results
