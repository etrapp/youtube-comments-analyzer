import numpy as np
from sklearn.cluster import KMeans
from sklearn.cluster import HDBSCAN  # nativo desde scikit-learn 1.3
from loguru import logger
from typing import List


class CommentClusterer:
    def __init__(self, method: str = "kmeans", n_clusters: int = 10):
        self.method = method
        self.n_clusters = n_clusters

    def cluster(self, embeddings: np.ndarray, comments: List[dict]) -> List[dict]:
        logger.info(f"Clusterizando {len(comments)} comentários com {self.method}...")

        labels = (
            self._hdbscan_cluster(embeddings)
            if self.method == "hdbscan"
            else self._kmeans_cluster(embeddings)
        )

        clusters = {}
        for idx, label in enumerate(labels):
            key = int(label)
            if key not in clusters:
                clusters[key] = []
            clusters[key].append({**comments[idx], "embedding_idx": idx})

        result = []
        for cluster_id, cluster_comments in clusters.items():
            if cluster_id == -1:  # ruído do HDBSCAN
                continue

            indices = [c["embedding_idx"] for c in cluster_comments]
            cluster_embeddings = embeddings[indices]
            centroid = cluster_embeddings.mean(axis=0)
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            top_indices = np.argsort(distances)[:5]
            representatives = [cluster_comments[i]["text"] for i in top_indices]

            result.append({
                "cluster_id": cluster_id,
                "size": len(cluster_comments),
                "representative_comments": representatives,
                "all_comments": cluster_comments,
            })

        result.sort(key=lambda x: x["size"], reverse=True)
        logger.success(f"{len(result)} clusters formados.")
        return result

    def _kmeans_cluster(self, embeddings: np.ndarray) -> np.ndarray:
        n = min(self.n_clusters, len(embeddings))
        km = KMeans(n_clusters=n, random_state=42, n_init="auto")
        return km.fit_predict(embeddings)

    def _hdbscan_cluster(self, embeddings: np.ndarray) -> np.ndarray:
        # HDBSCAN nativo do scikit-learn, sem dependência externa
        clusterer = HDBSCAN(min_cluster_size=5, metric="euclidean")
        return clusterer.fit_predict(embeddings)