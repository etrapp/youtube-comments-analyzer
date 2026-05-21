import json
import re
import httpx
from loguru import logger
from typing import List

from config.settings import settings
from analyzer.rag_pipeline import RAGPipeline


CLUSTER_ANALYSIS_PROMPT = """\
Você é um especialista em análise de sentimento de comentários do YouTube.

Contexto do vídeo:
{video_context}

Comentários do cluster {cluster_id} ({cluster_size} comentários no total):
{comments}

Responda APENAS com um objeto JSON válido, sem texto antes ou depois, sem markdown, sem blocos de código.
Use exatamente esta estrutura:

{{"sentiment": "positivo", "sentiment_score": 0.8, "intensity": "alto", "irony_detected": false, "main_topics": ["tema1", "tema2"], "positive_aspects": ["aspecto1"], "negative_aspects": [], "summary": "Resumo em uma frase."}}

Regras:
- sentiment deve ser exatamente um de: positivo, negativo, neutro, misto
- sentiment_score deve ser float entre 0.0 e 1.0
- intensity deve ser exatamente um de: alto, medio, baixo
- irony_detected deve ser true ou false
- Todos os textos em português
"""

VIDEO_CLASSIFICATION_PROMPT = """\
Você é um analista de conteúdo digital especializado em vídeos do YouTube.

Metadados do vídeo:
- Título: {title}
- Canal: {channel}
- Visualizações: {view_count}
- Likes: {like_count}
- Total de comentários analisados: {total_comments}

Resumo dos clusters:
{clusters_summary}

Score calculado: {score}/100

Responda APENAS com um objeto JSON válido, sem texto antes ou depois, sem markdown, sem blocos de código.
Use exatamente esta estrutura:

{{"category": "Satisfatório", "overall_sentiment": "positivo", "main_strengths": ["ponto1", "ponto2"], "main_weaknesses": ["ponto1"], "audience_profile": "Descrição do perfil.", "recommendations": ["recomendação1", "recomendação2"], "executive_summary": "Parágrafo de resumo aqui."}}

Regras:
- category deve ser exatamente um de: Excelente, Satisfatório, Mediano, Fraco, Crítico
- overall_sentiment deve ser exatamente um de: positivo, negativo, neutro, misto
- Todos os textos em português
"""

DEFAULT_CLUSTER_RESULT = {
    "sentiment": "neutro",
    "sentiment_score": 0.5,
    "intensity": "baixo",
    "irony_detected": False,
    "main_topics": [],
    "positive_aspects": [],
    "negative_aspects": [],
    "summary": "Análise indisponível.",
}

DEFAULT_CLASSIFICATION_RESULT = {
    "category": "Indisponível",
    "overall_sentiment": "neutro",
    "main_strengths": [],
    "main_weaknesses": [],
    "audience_profile": "",
    "recommendations": [],
    "executive_summary": "Classificação indisponível devido a erro de parsing.",
}

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OllamaBackend:
    def __init__(self):
        from ollama import Client
        self.client = Client(host=settings.ollama_base_url)
        self.model = settings.ollama_model
        self._check_connection()

    def _check_connection(self):
        try:
            self.client.list()
            logger.success(f"Ollama conectado. Modelo: {self.model}")
        except Exception as e:
            raise ConnectionError(f"Ollama não está acessível: {e}")

    def chat(self, prompt: str) -> str:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1},
        )
        return response["message"]["content"]


class OpenRouterBackend:
    def __init__(self):
        if not settings.openrouter_api_key:
            raise ValueError(
                "OPENROUTER_API_KEY não configurada no .env"
            )
        self.api_key = settings.openrouter_api_key
        self.model = settings.openrouter_model
        self._check_connection()

    def _check_connection(self):
        try:
            response = httpx.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10,
            )
            response.raise_for_status()
            logger.success(f"OpenRouter conectado. Modelo: {self.model}")
        except httpx.HTTPError as e:
            raise ConnectionError(f"OpenRouter não está acessível: {e}")

    def chat(self, prompt: str) -> str:
        response = httpx.post(
            OPENROUTER_API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/youtube-analyzer",
                "X-Title": "YouTube Analyzer",
            },
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()

        # Modelos free às vezes retornam erro de rate limit dentro do JSON
        if "error" in data:
            raise ValueError(f"Erro do OpenRouter: {data['error']}")

        return data["choices"][0]["message"]["content"]


class LLMAnalyzer:
    def __init__(self):
        self.rag = RAGPipeline()
        self.backend = self._init_backend()

    def _init_backend(self):
        backend = settings.llm_backend.lower()
        if backend == "openrouter":
            logger.info("Usando backend: OpenRouter")
            return OpenRouterBackend()
        else:
            logger.info("Usando backend: Ollama (local)")
            return OllamaBackend()

    def _call_llm(self, prompt: str) -> str:
        return self.backend.chat(prompt)

    def _parse_json(self, raw: str) -> dict:
        # Estratégia 1: JSON puro
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            pass

        # Estratégia 2: bloco ```json ... ```
        match = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Estratégia 3: primeiro { ... } encontrado
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Estratégia 4: corrige aspas simples
        fixed = raw.replace("'", '"')
        match = re.search(r"\{.*\}", fixed, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Nenhum JSON válido encontrado:\n{raw[:300]}")

    def _merge_with_default(self, parsed: dict, default: dict) -> dict:
        result = dict(default)
        result.update(parsed)
        return result

    def analyze_cluster(self, cluster: dict, video_id: str) -> dict:
        comments_text = "\n".join(
            [f"- {c}" for c in cluster["representative_comments"]]
        )
        query = " ".join(cluster["representative_comments"][:2])
        context = self.rag.retrieve_context(query, video_id)

        prompt = CLUSTER_ANALYSIS_PROMPT.format(
            video_context=context or "Contexto não disponível.",
            cluster_id=cluster["cluster_id"],
            cluster_size=cluster["size"],
            comments=comments_text,
        )

        logger.info(f"Analisando cluster {cluster['cluster_id']} com LLM...")

        try:
            raw = self._call_llm(prompt)
            parsed = self._parse_json(raw)
            result = self._merge_with_default(parsed, DEFAULT_CLUSTER_RESULT)
            result["cluster_id"] = cluster["cluster_id"]
            result["cluster_size"] = cluster["size"]
            return result
        except Exception as e:
            logger.warning(f"Falha na análise do cluster {cluster['cluster_id']}: {e}")
            return {
                **DEFAULT_CLUSTER_RESULT,
                "cluster_id": cluster["cluster_id"],
                "cluster_size": cluster["size"],
            }

    def analyze_all_clusters(self, clusters: List[dict], video_id: str) -> List[dict]:
        results = []
        total = len(clusters)
        for i, cluster in enumerate(clusters):
            logger.info(f"Progresso: {i+1}/{total} clusters")
            analysis = self.analyze_cluster(cluster, video_id)
            results.append(analysis)
        return results

    def classify_video(
        self,
        metadata: dict,
        cluster_analyses: List[dict],
        score: float,
        total_comments: int,
    ) -> dict:
        clusters_summary = "\n".join([
            f"- Cluster {a['cluster_id']} ({a['cluster_size']} comentários): "
            f"{a.get('summary', 'N/A')} | "
            f"Sentimento: {a.get('sentiment', 'neutro')} "
            f"({float(a.get('sentiment_score', 0.5)):.2f})"
            for a in cluster_analyses
        ])

        prompt = VIDEO_CLASSIFICATION_PROMPT.format(
            title=metadata.get("title", ""),
            channel=metadata.get("channel", ""),
            view_count=metadata.get("view_count", 0),
            like_count=metadata.get("like_count", 0),
            total_comments=total_comments,
            clusters_summary=clusters_summary,
            score=round(score, 1),
        )

        logger.info("Gerando classificação final do vídeo com LLM...")

        try:
            raw = self._call_llm(prompt)
            parsed = self._parse_json(raw)
            return self._merge_with_default(parsed, DEFAULT_CLASSIFICATION_RESULT)
        except Exception as e:
            logger.warning(f"Falha na classificação final: {e}")
            return DEFAULT_CLASSIFICATION_RESULT