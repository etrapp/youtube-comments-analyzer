from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # YouTube API
    youtube_api_key: str = ""

    # Ollama (mantido como fallback)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "phi3:latest"
    ollama_embed_model: str = "nomic-embed-text"

    # OpenRouter
    openrouter_api_key: str = ""
    openrouter_model: str = "google/gemma-3-12b-it:free"

    # Backend ativo: "ollama" ou "openrouter"
    llm_backend: str = "ollama"

    # Coleta
    max_comments_per_video: int = 500
    comments_per_page: int = 100

    # Clustering
    min_cluster_size: int = 5
    n_clusters_kmeans: int = 10
    min_cluster_size_for_individual_analysis: int = 10

    # Score
    weight_sentiment: float = 0.45
    weight_engagement: float = 0.25
    weight_consistency: float = 0.20
    weight_volume: float = 0.10

    # Paths
    cache_db_path: str = str(BASE_DIR / "data" / "cache" / "comments.db")
    vector_store_path: str = str(BASE_DIR / "data" / "vector_store")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
