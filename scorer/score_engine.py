from loguru import logger
from typing import List

from config.settings import settings


CATEGORY_THRESHOLDS = [
    (85, "Excelente"),
    (76, "Satisfatório"),
    (50, "Mediano"),
    (20, "Fraco"),
    (0,  "Crítico"),
]


class ScoreEngine:
    """
    Calcula o score composto de satisfação do vídeo
    com base nas análises de clusters e metadados.
    """

    def __init__(self):
        self.w_sentiment   = settings.weight_sentiment
        self.w_engagement  = settings.weight_engagement
        self.w_consistency = settings.weight_consistency
        self.w_volume      = settings.weight_volume

    @staticmethod
    def _normalize_sentiment_score(sentiment: str, score: float) -> float:
        """
        Garante que sentiment_score sempre representa grau de positividade.
        0.0 = muito negativo, 1.0 = muito positivo.

        Alguns modelos retornam o score como intensidade da emoção
        independente do sentimento (ex: negativo com score 0.78).
        Esta função corrige isso invertendo o valor quando necessário.
        """
        if sentiment == "negativo":
            return 1.0 - score
        if sentiment == "neutro":
            return 0.5
        # positivo e misto mantém o valor original
        return score

    def _sentiment_score(self, cluster_analyses: List[dict]) -> float:
        """
        Média ponderada do sentiment_score de cada cluster,
        onde o peso é o tamanho do cluster.
        Aplica normalização para garantir escala consistente.
        """
        total_comments = sum(a["cluster_size"] for a in cluster_analyses)
        if total_comments == 0:
            return 0.5

        weighted_sum = sum(
            self._normalize_sentiment_score(
                a.get("sentiment", "neutro"),
                a.get("sentiment_score", 0.5),
            ) * a["cluster_size"]
            for a in cluster_analyses
        )
        return weighted_sum / total_comments

    def _engagement_score(self, metadata: dict, total_comments: int) -> float:
        """
        Ratio entre likes e visualizações normalizado (0–1).
        Um ratio de 0.05 (5%) já é considerado excelente no YouTube.
        """
        views = metadata.get("view_count", 1) or 1
        likes = metadata.get("like_count", 0)
        like_ratio = min(likes / views, 1.0)
        return min(like_ratio / 0.05, 1.0)

    def _consistency_score(self, cluster_analyses: List[dict]) -> float:
        """
        Avalia coerência do conteúdo com a expectativa do público.
        Clusters com ironia detectada penalizam o score de consistência.
        """
        if not cluster_analyses:
            return 0.5

        irony_clusters = sum(
            1 for a in cluster_analyses if a.get("irony_detected", False)
        )
        irony_ratio = irony_clusters / len(cluster_analyses)
        return 1.0 - irony_ratio

    def _volume_score(self, metadata: dict, total_comments: int) -> float:
        """
        Avalia o volume de comentários em relação às visualizações.
        Uma taxa de 0.5% comentários/views ou mais é considerada alta.
        """
        views = metadata.get("view_count", 1) or 1
        comment_ratio = total_comments / views
        return min(comment_ratio / 0.005, 1.0)

    def compute(
        self,
        metadata: dict,
        cluster_analyses: List[dict],
        total_comments: int,
    ) -> dict:
        s_sentiment   = self._sentiment_score(cluster_analyses)
        s_engagement  = self._engagement_score(metadata, total_comments)
        s_consistency = self._consistency_score(cluster_analyses)
        s_volume      = self._volume_score(metadata, total_comments)

        final_score = (
            s_sentiment   * self.w_sentiment   +
            s_engagement  * self.w_engagement  +
            s_consistency * self.w_consistency +
            s_volume      * self.w_volume
        ) * 100

        category = next(
            label for threshold, label in CATEGORY_THRESHOLDS
            if final_score >= threshold
        )

        result = {
            "final_score": round(final_score, 2),
            "category": category,
            "breakdown": {
                "sentiment":   round(s_sentiment * 100, 2),
                "engagement":  round(s_engagement * 100, 2),
                "consistency": round(s_consistency * 100, 2),
                "volume":      round(s_volume * 100, 2),
            },
            "weights": {
                "sentiment":   self.w_sentiment,
                "engagement":  self.w_engagement,
                "consistency": self.w_consistency,
                "volume":      self.w_volume,
            },
        }

        logger.success(
            f"Score final: {result['final_score']}/100 — {category} | "
            f"Sentimento: {result['breakdown']['sentiment']} | "
            f"Engajamento: {result['breakdown']['engagement']}"
        )

        return result