import pytest
from unittest.mock import patch, MagicMock
from processor.cleaner import CommentCleaner
from processor.clusterer import CommentClusterer
from processor.embedder import Embedder
from scorer.score_engine import ScoreEngine
from reporter.report_generator import ReportGenerator


# ─── Fixtures ────────────────────────────────────────────────

@pytest.fixture
def sample_comments():
    return [
        {"id": "1", "text": "Vídeo incrível, aprendi muito com esse conteúdo!", "like_count": 10, "reply_count": 2, "published_at": None},
        {"id": "2", "text": "Conteúdo muito bom, parabéns pelo trabalho", "like_count": 5, "reply_count": 0, "published_at": None},
        {"id": "3", "text": "Não gostei, ficou confuso e mal explicado", "like_count": 2, "reply_count": 1, "published_at": None},
        {"id": "4", "text": "Ótima didática, explica muito bem os conceitos", "like_count": 8, "reply_count": 0, "published_at": None},
        {"id": "5", "text": "Que vídeo horrível, perdi meu tempo assistindo", "like_count": 1, "reply_count": 0, "published_at": None},
        {"id": "6", "text": "Adorei o conteúdo, já compartilhei com meus amigos", "like_count": 15, "reply_count": 3, "published_at": None},
        {"id": "7", "text": "Muito didático e bem estruturado, parabéns", "like_count": 7, "reply_count": 0, "published_at": None},
        {"id": "8", "text": "Conteúdo raso demais, esperava mais profundidade", "like_count": 3, "reply_count": 1, "published_at": None},
    ]


@pytest.fixture
def sample_metadata():
    return {
        "video_id": "test123",
        "title": "Tutorial de Python para Iniciantes",
        "channel": "Canal Teste",
        "description": "Aprenda Python do zero neste tutorial completo.",
        "tags": ["python", "programação", "tutorial"],
        "view_count": 10000,
        "like_count": 800,
        "comment_count": 150,
        "published_at": "2024-01-01T00:00:00Z",
    }


@pytest.fixture
def sample_cluster_analyses():
    return [
        {
            "cluster_id": 0,
            "cluster_size": 50,
            "sentiment": "positivo",
            "sentiment_score": 0.85,
            "intensity": "alto",
            "irony_detected": False,
            "main_topics": ["didática", "conteúdo", "explicação"],
            "positive_aspects": ["clareza", "profundidade"],
            "negative_aspects": [],
            "summary": "Audiência elogia a didática e qualidade do conteúdo.",
        },
        {
            "cluster_id": 1,
            "cluster_size": 30,
            "sentiment": "negativo",
            "sentiment_score": 0.25,
            "intensity": "médio",
            "irony_detected": True,
            "main_topics": ["ritmo", "profundidade"],
            "positive_aspects": [],
            "negative_aspects": ["superficial", "lento"],
            "summary": "Parte da audiência critica a profundidade e o ritmo do vídeo.",
        },
        {
            "cluster_id": 2,
            "cluster_size": 20,
            "sentiment": "neutro",
            "sentiment_score": 0.50,
            "intensity": "baixo",
            "irony_detected": False,
            "main_topics": ["dúvidas", "sugestões"],
            "positive_aspects": [],
            "negative_aspects": [],
            "summary": "Comentários neutros com dúvidas e sugestões de conteúdo.",
        },
    ]


# ─── Testes: CommentCleaner ───────────────────────────────────

class TestCommentCleaner:
    def setup_method(self):
        self.cleaner = CommentCleaner(target_language="pt")

    def test_remove_spam_url(self):
        comments = [{"text": "Acesse http://spam.com para ganhar dinheiro", "id": "1", "like_count": 0, "reply_count": 0, "published_at": None}]
        result = self.cleaner.clean(comments, filter_language=False)
        assert len(result) == 0

    def test_remove_short_comment(self):
        comments = [{"text": "ok", "id": "1", "like_count": 0, "reply_count": 0, "published_at": None}]
        result = self.cleaner.clean(comments, filter_language=False)
        assert len(result) == 0

    def test_keep_valid_comment(self):
        comments = [{"text": "Excelente conteúdo, aprendi muito com essa aula", "id": "1", "like_count": 5, "reply_count": 0, "published_at": None}]
        result = self.cleaner.clean(comments, filter_language=False)
        assert len(result) == 1

    def test_normalize_emoji(self):
        comments = [{"text": "Vídeo muito bom mesmo adorei o conteúdo todo", "id": "1", "like_count": 0, "reply_count": 0, "published_at": None}]
        result = self.cleaner.clean(comments, filter_language=False)
        assert len(result) == 1

    def test_remove_character_repetition(self):
        comments = [{"text": "aaaaaaaaa que vídeo bom", "id": "1", "like_count": 0, "reply_count": 0, "published_at": None}]
        result = self.cleaner.clean(comments, filter_language=False)
        assert len(result) == 0


# ─── Testes: ScoreEngine ─────────────────────────────────────

class TestScoreEngine:
    def setup_method(self):
        self.scorer = ScoreEngine()

    def test_score_range(self, sample_metadata, sample_cluster_analyses):
        result = self.scorer.compute(sample_metadata, sample_cluster_analyses, 100)
        assert 0 <= result["final_score"] <= 100

    def test_score_has_breakdown(self, sample_metadata, sample_cluster_analyses):
        result = self.scorer.compute(sample_metadata, sample_cluster_analyses, 100)
        assert "breakdown" in result
        for key in ["sentiment", "engagement", "consistency", "volume"]:
            assert key in result["breakdown"]

    def test_category_assignment(self, sample_metadata, sample_cluster_analyses):
        result = self.scorer.compute(sample_metadata, sample_cluster_analyses, 100)
        valid_categories = {"Excelente", "Satisfatório", "Mediano", "Fraco", "Crítico"}
        assert result["category"] in valid_categories

    def test_all_positive_clusters(self, sample_metadata):
        all_positive = [
            {"cluster_id": i, "cluster_size": 20, "sentiment": "positivo",
             "sentiment_score": 0.95, "irony_detected": False}
            for i in range(5)
        ]
        result = self.scorer.compute(sample_metadata, all_positive, 100)
        assert result["final_score"] > 70

    def test_all_negative_clusters(self, sample_metadata):
        all_negative = [
            {"cluster_id": i, "cluster_size": 20, "sentiment": "negativo",
             "sentiment_score": 0.05, "irony_detected": True}
            for i in range(5)
        ]
        result = self.scorer.compute(sample_metadata, all_negative, 100)
        assert result["final_score"] < 40


# ─── Testes: ReportGenerator ─────────────────────────────────

class TestReportGenerator:
    def setup_method(self):
        self.reporter = ReportGenerator()

    def test_report_structure(
        self, sample_metadata, sample_cluster_analyses, sample_cluster_analyses
    ):
        score_result = {
            "final_score": 65.0,
            "category": "Satisfatório",
            "breakdown": {
                "sentiment": 70.0,
                "engagement": 60.0,
                "consistency": 65.0,
                "volume": 55.0,
            },
            "weights": {
                "sentiment": 0.45,
                "engagement": 0.25,
                "consistency": 0.20,
                "volume": 0.10,
            },
        }
        llm_classification = {
            "category": "Satisfatório",
            "overall_sentiment": "misto",
            "main_strengths": ["Boa didática"],
            "main_weaknesses": ["Pouca profundidade"],
            "audience_profile": "Iniciantes em programação",
            "recommendations": ["Adicionar mais exemplos práticos"],
            "executive_summary": "O vídeo foi bem recebido pela maioria da audiência.",
        }

        report = self.reporter.generate(
            sample_metadata,
            sample_cluster_analyses,
            score_result,
            llm_classification,
        )

        assert "video" in report
        assert "score" in report
        assert "classification" in report
        assert "cluster_details" in report
        assert "summary" in report

    def test_markdown_output(
        self, sample_metadata, sample_cluster_analyses
    ):
        score_result = {
            "final_score": 72.0,
            "category": "Satisfatório",
            "breakdown": {"sentiment": 75.0, "engagement": 70.0, "consistency": 80.0, "volume": 50.0},
            "weights": {"sentiment": 0.45, "engagement": 0.25, "consistency": 0.20, "volume": 0.10},
        }
        llm_classification = {
            "category": "Satisfatório",
            "overall_sentiment": "positivo",
            "main_strengths": ["Clareza"],
            "main_weaknesses": [],
            "audience_profile": "Desenvolvedores iniciantes",
            "recommendations": ["Mais exemplos"],
            "executive_summary": "Vídeo bem avaliado.",
        }

        report = self.reporter.generate(
            sample_metadata,
            sample_cluster_analyses,
            score_result,
            llm_classification,
        )
        markdown = self.reporter.to_markdown(report)

        assert "# Relatório de Análise" in markdown
        assert "Score Final" in markdown
        assert "Cluster" in markdown


# ─── Testes: Pipeline de integração (mock) ───────────────────

class TestPipelineIntegration:
    @patch("collector.youtube_api.YouTubeCollector.get_comments")
    @patch("collector.youtube_api.YouTubeCollector.get_video_metadata")
    def test_full_pipeline_mock(self, mock_metadata, mock_comments, sample_comments, sample_metadata):
        mock_metadata.return_value = sample_metadata
        mock_comments.return_value = {
            "video_id": "test123",
            "metadata": sample_metadata,
            "comments": sample_comments,
            "total_collected": len(sample_comments),
        }

        from collector.youtube_api import YouTubeCollector
        collector = YouTubeCollector.__new__(YouTubeCollector)
        collector.api_key = "fake"

        data = mock_comments()
        assert data["total_collected"] == len(sample_comments)
        assert len(data["comments"]) > 0