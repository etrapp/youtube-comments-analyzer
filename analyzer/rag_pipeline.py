from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from loguru import logger
from pathlib import Path
from typing import List, Optional
import pickle

from config.settings import settings


class RAGPipeline:
    """
    Pipeline RAG usando FAISS como vector store local.
    Não requer compilação C++ e funciona nativamente no Windows.
    """

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="paraphrase-multilingual-MiniLM-L12-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        self.store_path = Path(settings.vector_store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)

        # Índice FAISS por video_id — cada vídeo tem seu próprio índice
        self._indexes: dict = {}

    def _index_path(self, video_id: str) -> Path:
        return self.store_path / f"{video_id}.faiss"

    def _load_index(self, video_id: str) -> Optional[FAISS]:
        path = self._index_path(video_id)
        if path.exists():
            logger.info(f"Carregando índice FAISS existente para {video_id}...")
            return FAISS.load_local(
                str(path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        return None

    def _save_index(self, video_id: str, index: FAISS):
        path = self._index_path(video_id)
        index.save_local(str(path))
        logger.info(f"Índice FAISS salvo em {path}")

    def index_video(self, metadata: dict) -> None:
        video_id = metadata.get("video_id", "unknown")
        logger.info(f"Indexando contexto do vídeo {video_id} no FAISS...")

        raw_text = f"""
        Título: {metadata.get('title', '')}
        Canal: {metadata.get('channel', '')}
        Descrição: {metadata.get('description', '')}
        Tags: {', '.join(metadata.get('tags', []))}
        Visualizações: {metadata.get('view_count', 0)}
        Likes: {metadata.get('like_count', 0)}
        """.strip()

        chunks = self.splitter.split_text(raw_text)
        documents = [
            Document(
                page_content=chunk,
                metadata={"video_id": video_id, "source": "metadata"},
            )
            for chunk in chunks
        ]

        # Cria ou atualiza o índice do vídeo
        existing = self._load_index(video_id)
        if existing:
            existing.add_documents(documents)
            self._save_index(video_id, existing)
            self._indexes[video_id] = existing
        else:
            index = FAISS.from_documents(documents, self.embeddings)
            self._save_index(video_id, index)
            self._indexes[video_id] = index

        logger.success(f"{len(documents)} chunks indexados para o vídeo {video_id}.")

    def retrieve_context(self, query: str, video_id: str, k: int = 3) -> str:
        # Tenta memória primeiro, depois disco
        index = self._indexes.get(video_id) or self._load_index(video_id)

        if not index:
            logger.warning(f"Nenhum índice encontrado para o vídeo {video_id}.")
            return ""

        results = index.similarity_search(query, k=k)

        if not results:
            logger.warning("Nenhum contexto encontrado no FAISS.")
            return ""

        return "\n\n".join([doc.page_content for doc in results])

    def clear_video(self, video_id: str) -> None:
        path = self._index_path(video_id)
        if path.exists():
            import shutil
            shutil.rmtree(path, ignore_errors=True)
            path.unlink(missing_ok=True)
        self._indexes.pop(video_id, None)
        logger.info(f"Índice do vídeo {video_id} removido.")