"""
Enhanced Embedding Service for generating vector embeddings from text using SentenceTransformers.
"""

import logging
import asyncio
from typing import List, Optional, Union
import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service for generating text embeddings efficiently and safely.
    Supports both single and batch text inputs.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.model: Optional[SentenceTransformer] = None
        self.embedding_dim: Optional[int] = None
        self._load_model()

    def _load_model(self):
        """Load the SentenceTransformer model with graceful error handling."""
        try:
            logger.info(f"🔄 Loading embedding model: {self.model_name} ...")
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"✅ Model '{self.model_name}' loaded successfully "
                        f"(Embedding dimension: {self.embedding_dim})")
        except Exception as e:
            logger.exception(f"❌ Failed to load embedding model '{self.model_name}': {e}")
            raise RuntimeError(f"Error loading embedding model: {e}")

    async def _run_in_executor(self, func, *args):
        """Run blocking operations asynchronously."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, func, *args)

    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generate an embedding vector for a single text input.
        Returns:
            List[float]: Embedding vector.
        """
        if not self.model:
            raise RuntimeError("Embedding model not loaded")

        text = text.strip()
        if not text:
            logger.warning("Empty text provided to generate_embedding()")
            return [0.0] * (self.embedding_dim or 384)

        try:
            embedding = await self._run_in_executor(
                lambda: self.model.encode(text, convert_to_tensor=False, show_progress_bar=False)
            )
            return embedding.tolist()
        except Exception as e:
            logger.exception(f"Error generating embedding for text: {e}")
            raise RuntimeError("Embedding generation failed") from e

    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple text inputs.
        Automatically filters out empty strings.
        """
        if not self.model:
            raise RuntimeError("Embedding model not loaded")

        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            logger.warning("Empty or invalid text list provided to generate_embeddings()")
            return []

        try:
            embeddings = await self._run_in_executor(
                lambda: self.model.encode(texts, convert_to_tensor=False, show_progress_bar=False)
            )
            return [emb.tolist() for emb in embeddings]
        except Exception as e:
            logger.exception(f"Error generating embeddings batch: {e}")
            raise RuntimeError("Batch embedding generation failed") from e

    def get_dimension(self) -> int:
        """Return the embedding dimension of the model."""
        if not self.embedding_dim:
            raise RuntimeError("Embedding model not initialized")
        return self.embedding_dim

    def is_model_loaded(self) -> bool:
        """Check if the embedding model is ready."""
        return self.model is not None
