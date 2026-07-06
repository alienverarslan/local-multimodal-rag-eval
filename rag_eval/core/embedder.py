"""Multi-provider embedding interface.

Supported providers:
    local   -> BGE-M3 (FlagEmbedding) — multilingual, dense + sparse
    openai  -> OpenAI Embeddings API
    cohere  -> Cohere Embeddings API (embed-multilingual-v3.0)
    ollama  -> Ollama embeddings endpoint
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np

from rag_eval.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseEmbedder(ABC):
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Returns a normalized (N, dim) embedding matrix."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Returns a single (dim,) query embedding."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider/model identifier."""

    def encode_sparse(self, texts: List[str]) -> List[Dict[str, float]]:
        """Sparse token weights (only BGEEmbedder supports this)."""
        return [{} for _ in texts]


# ---------------------------------------------------------------------------
# 1. BGE-M3 (local)
# ---------------------------------------------------------------------------

class BGEEmbedder(BaseEmbedder):
    """BAAI/bge-m3 — dense + sparse support via the FlagEmbedding library."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cuda",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size

        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError:
            raise ImportError("FlagEmbedding not installed: pip install FlagEmbedding")

        import torch

        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not found, using CPU.")
            device = "cpu"

        self._device = device
        logger.info(f"Loading BGE-M3: {model_name} ({device})")
        self._model = BGEM3FlagModel(model_name, use_fp16=(device == "cuda"))
        logger.info("BGE-M3 loaded.")

    @property
    def name(self) -> str:
        return f"bge-m3:{self.model_name}"

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 1024))
        output = self._model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
        )
        embeddings = np.array(output["dense_vecs"], dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-8)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def encode_sparse(self, texts: List[str]) -> List[Dict[str, float]]:
        """Returns token-level sparse weights."""
        output = self._model.encode(
            texts,
            batch_size=self.batch_size,
            return_dense=False,
            return_sparse=True,
        )
        results: List[Dict[str, float]] = []
        for weights in output["lexical_weights"]:
            results.append({str(k): float(v) for k, v in weights.items()})
        return results


# ---------------------------------------------------------------------------
# 2. OpenAI
# ---------------------------------------------------------------------------

class OpenAIEmbedder(BaseEmbedder):
    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        batch_size: int = 64,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        except ImportError:
            raise ImportError("openai not installed: pip install openai")

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._client.embeddings.create(model=self.model, input=batch)
            all_embeddings.extend([d.embedding for d in response.data])
        arr = np.array(all_embeddings, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + 1e-8)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


# ---------------------------------------------------------------------------
# 3. Cohere
# ---------------------------------------------------------------------------

class CohereEmbedder(BaseEmbedder):
    def __init__(
        self,
        model: str = "embed-multilingual-v3.0",
        api_key: Optional[str] = None,
        batch_size: int = 48,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        try:
            import cohere
            self._client = cohere.Client(api_key or os.environ.get("COHERE_API_KEY", ""))
        except ImportError:
            raise ImportError("cohere not installed: pip install cohere")

    @property
    def name(self) -> str:
        return f"cohere:{self.model}"

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._client.embed(
                texts=batch,
                model=self.model,
                input_type="search_document",
            )
            all_embeddings.extend(response.embeddings)
        arr = np.array(all_embeddings, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + 1e-8)

    def embed_query(self, text: str) -> np.ndarray:
        try:
            import cohere
        except ImportError:
            raise
        response = self._client.embed(
            texts=[text],
            model=self.model,
            input_type="search_query",
        )
        arr = np.array(response.embeddings[0], dtype=np.float32)
        return arr / (np.linalg.norm(arr) + 1e-8)


# ---------------------------------------------------------------------------
# 4. Ollama
# ---------------------------------------------------------------------------

class OllamaEmbedder(BaseEmbedder):
    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: Optional[str] = None,
    ) -> None:
        self.model = model
        try:
            import ollama
            self._client = ollama.Client(host=host) if host else ollama.Client()
        except ImportError:
            raise ImportError("ollama not installed: pip install ollama")

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        embeddings: List[List[float]] = []
        for text in texts:
            response = self._client.embeddings(model=self.model, prompt=text)
            embeddings.append(response["embedding"])
        arr = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + 1e-8)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class EmbedderFactory:
    @staticmethod
    def create(config: Dict[str, Any]) -> BaseEmbedder:
        provider = config.get("provider", "local")
        model = config.get("model", "BAAI/bge-m3")
        device = config.get("device", "cuda")
        batch_size = config.get("batch_size", 32)

        if provider == "local":
            return BGEEmbedder(model_name=model, device=device, batch_size=batch_size)
        if provider == "openai":
            return OpenAIEmbedder(model=model, batch_size=batch_size)
        if provider == "cohere":
            return CohereEmbedder(model=model, batch_size=batch_size)
        if provider == "ollama":
            return OllamaEmbedder(
                model=model,
                host=config.get("host"),
            )
        raise ValueError(f"Unknown embedding provider: {provider!r}")
