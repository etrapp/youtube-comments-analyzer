import traceback
import sqlite3

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from loguru import logger

from collector.youtube_api import YouTubeCollector
from processor.cleaner import CommentCleaner
from processor.embedder import Embedder
from processor.clusterer import CommentClusterer
from analyzer.rag_pipeline import RAGPipeline
from analyzer.llm_analyzer import LLMAnalyzer
from scorer.score_engine import ScoreEngine
from reporter.report_generator import ReportGenerator
from config.settings import settings

app = FastAPI(
    title="YouTube Analyzer API",
    description="Análise de satisfação de vídeos do YouTube com IA local.",
    version="1.0.0",
)


class AnalyzeRequest(BaseModel):
    url: str
    use_cache: bool = True
    cluster_method: str = "kmeans"
    filter_language: bool = True
    target_language: str = "pt"


def run_pipeline(request: AnalyzeRequest) -> dict:
    collector = YouTubeCollector()
    cleaner   = CommentCleaner(target_language=request.target_language)
    embedder  = Embedder()
    clusterer = CommentClusterer(method=request.cluster_method)
    rag       = RAGPipeline()
    analyzer  = LLMAnalyzer()
    scorer    = ScoreEngine()
    reporter  = ReportGenerator()

    # 1. Coleta
    video_id = collector.extract_video_id(request.url)
    data     = collector.get_comments(video_id, use_cache=request.use_cache)
    metadata = data["metadata"]

    if not metadata:
        raise ValueError("Metadados do vídeo não encontrados.")

    # 2. Limpeza
    clean_comments = cleaner.clean(
        data["comments"],
        filter_language=request.filter_language,
    )

    if len(clean_comments) < 5:
        raise ValueError("Comentários insuficientes após limpeza para análise.")

    # 3. Embeddings e Clustering
    texts      = [c["text"] for c in clean_comments]
    embeddings = embedder.embed(texts)
    clusters   = clusterer.cluster(embeddings, clean_comments)

    # 4. RAG — indexa o contexto do vídeo
    rag.index_video(metadata)

    # 5. Análise LLM por cluster
    cluster_analyses = analyzer.analyze_all_clusters(clusters, video_id)

    # 6. Score composto
    score_result = scorer.compute(metadata, cluster_analyses, len(clean_comments))

    # 7. Classificação final via LLM
    llm_classification = analyzer.classify_video(
        metadata,
        cluster_analyses,
        score_result["final_score"],
        len(clean_comments),
    )

    # 8. Relatório consolidado
    report = reporter.generate(
        metadata, cluster_analyses, score_result, llm_classification
    )

    return report


@app.post("/analyze")
def analyze_video(request: AnalyzeRequest):
    try:
        logger.info(f"Requisição recebida para: {request.url}")
        report = run_pipeline(request)
        return {
            "video_id": report["video"]["id"],
            "title":    report["video"]["title"],
            "score":    report["score"]["final_score"],
            "category": report["score"]["category"],
            "report":   report,
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Erro inesperado: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Erro interno no servidor.")


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/cache/{video_id}")
def get_cached(video_id: str):
    collector = YouTubeCollector()
    cached = collector._cache_get(video_id)
    if not cached:
        raise HTTPException(status_code=404, detail="Cache não encontrado.")
    return {
        "video_id":       video_id,
        "total_comments": cached.get("total_collected", 0),
        "cached":         True,
    }


@app.delete("/cache/{video_id}")
def clear_cache(video_id: str):
    conn = sqlite3.connect(settings.cache_db_path)
    conn.execute("DELETE FROM comment_cache WHERE video_id = ?", (video_id,))
    conn.commit()
    conn.close()
    return {"message": f"Cache do vídeo {video_id} removido."}