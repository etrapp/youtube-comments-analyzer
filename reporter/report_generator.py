from datetime import datetime
from typing import List
from loguru import logger
import json


class ReportGenerator:
    """
    Gera o relatório final consolidado da análise do vídeo.
    """

    def generate(
        self,
        metadata: dict,
        cluster_analyses: List[dict],
        score_result: dict,
        llm_classification: dict,
    ) -> dict:
        logger.info("Gerando relatório final...")

        report = {
            "generated_at": datetime.utcnow().isoformat(),
            "video": {
                "id": metadata.get("video_id"),
                "title": metadata.get("title"),
                "channel": metadata.get("channel"),
                "published_at": metadata.get("published_at"),
                "url": f"https://youtube.com/watch?v={metadata.get('video_id')}",
                "stats": {
                    "views": metadata.get("view_count", 0),
                    "likes": metadata.get("like_count", 0),
                    "comments": metadata.get("comment_count", 0),
                },
            },
            "score": score_result,
            "classification": llm_classification,
            "cluster_details": cluster_analyses,
            "summary": self._build_summary(
                metadata, score_result, llm_classification, cluster_analyses
            ),
        }

        return report

    def _build_summary(
        self,
        metadata: dict,
        score_result: dict,
        llm_classification: dict,
        cluster_analyses: List[dict],
    ) -> dict:
        total_clusters = len(cluster_analyses)
        positive = sum(
            1 for a in cluster_analyses if a.get("sentiment") == "positivo"
        )
        negative = sum(
            1 for a in cluster_analyses if a.get("sentiment") == "negativo"
        )
        irony_count = sum(
            1 for a in cluster_analyses if a.get("irony_detected", False)
        )

        all_topics = []
        for a in cluster_analyses:
            all_topics.extend(a.get("main_topics", []))

        # Top 5 temas mais frequentes
        topic_freq = {}
        for topic in all_topics:
            topic_freq[topic] = topic_freq.get(topic, 0) + 1
        top_topics = sorted(topic_freq, key=topic_freq.get, reverse=True)[:5]

        return {
            "total_clusters_analyzed": total_clusters,
            "positive_clusters": positive,
            "negative_clusters": negative,
            "neutral_or_mixed_clusters": total_clusters - positive - negative,
            "irony_detected_in_clusters": irony_count,
            "top_topics": top_topics,
            "final_score": score_result["final_score"],
            "category": score_result["category"],
            "executive_summary": llm_classification.get("executive_summary", ""),
        }

    def to_json(self, report: dict, indent: int = 2) -> str:
        return json.dumps(report, ensure_ascii=False, indent=indent)

    def to_markdown(self, report: dict) -> str:
        v = report["video"]
        s = report["score"]
        c = report["classification"]
        summary = report["summary"]

        lines = [
            f"# Relatório de Análise — {v['title']}",
            f"\n**Canal:** {v['channel']}",
            f"**URL:** {v['url']}",
            f"**Gerado em:** {report['generated_at']}",
            f"\n---\n",
            f"## Score Final: {s['final_score']}/100 — {s['category']}",
            f"\n| Dimensão     | Score |",
            f"|--------------|-------|",
            f"| Sentimento   | {s['breakdown']['sentiment']} |",
            f"| Engajamento  | {s['breakdown']['engagement']} |",
            f"| Consistência | {s['breakdown']['consistency']} |",
            f"| Volume       | {s['breakdown']['volume']} |",
            f"\n---\n",
            f"## Classificação Geral",
            f"\n**Categoria:** {c.get('category')}",
            f"**Sentimento geral:** {c.get('overall_sentiment')}",
            f"**Perfil da audiência:** {c.get('audience_profile')}",
            f"\n{c.get('executive_summary', '')}",
            f"\n### Pontos Fortes",
        ]

        for item in c.get("main_strengths", []):
            lines.append(f"- {item}")

        lines.append(f"\n### Pontos Fracos")
        for item in c.get("main_weaknesses", []):
            lines.append(f"- {item}")

        lines.append(f"\n### Recomendações")
        for item in c.get("recommendations", []):
            lines.append(f"- {item}")

        lines += [
            f"\n---\n",
            f"## Temas Mais Discutidos",
            f"\n{', '.join(summary['top_topics']) or 'N/A'}",
            f"\n---\n",
            f"## Detalhes por Cluster",
        ]

        for cluster in report["cluster_details"]:
            lines += [
                f"\n### Cluster {cluster['cluster_id']} ({cluster['cluster_size']} comentários)",
                f"**Sentimento:** {cluster['sentiment']} ({cluster['sentiment_score']:.2f})",
                f"**Intensidade:** {cluster['intensity']}",
                f"**Ironia detectada:** {'Sim' if cluster['irony_detected'] else 'Não'}",
                f"**Resumo:** {cluster['summary']}",
                f"**Tópicos:** {', '.join(cluster.get('main_topics', []))}",
            ]

        return "\n".join(lines)