from sentence_transformers import SentenceTransformer
from loguru import logger
import numpy as np
from typing import List


class Embedder:
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        logger.info(f"Carregando modelo de embeddings: {model_name}")
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        logger.info(f"Gerando embeddings para {len(texts)} textos...")
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
