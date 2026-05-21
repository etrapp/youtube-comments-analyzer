from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from loguru import logger
from typing import Optional
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from config.settings import settings


class YouTubeCollector:
    def __init__(self):
        self.api_key = settings.youtube_api_key
        self.youtube = build("youtube", "v3", developerKey=self.api_key)
        self._init_cache()

    def _init_cache(self):
        Path(settings.cache_db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(settings.cache_db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS comment_cache (
                video_id  TEXT PRIMARY KEY,
                data      TEXT NOT NULL,
                cached_at TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def _cache_get(self, video_id: str) -> Optional[dict]:
        conn = sqlite3.connect(settings.cache_db_path)
        row = conn.execute(
            "SELECT data FROM comment_cache WHERE video_id = ?", (video_id,)
        ).fetchone()
        conn.close()
        if row:
            logger.info(f"Cache hit para vídeo {video_id}")
            return json.loads(row[0])
        return None

    def _cache_set(self, video_id: str, data: dict):
        conn = sqlite3.connect(settings.cache_db_path)
        conn.execute(
            "INSERT OR REPLACE INTO comment_cache VALUES (?, ?, ?)",
            (video_id, json.dumps(data, ensure_ascii=False), datetime.utcnow().isoformat()),
        )
        conn.commit()
        conn.close()

    def extract_video_id(self, url_or_id: str) -> str:
        if "youtube.com/watch?v=" in url_or_id:
            return url_or_id.split("v=")[1].split("&")[0]
        if "youtu.be/" in url_or_id:
            return url_or_id.split("youtu.be/")[1].split("?")[0]
        return url_or_id

    def get_video_metadata(self, video_id: str) -> dict:
        logger.info(f"Buscando metadados do vídeo {video_id}")
        try:
            response = self.youtube.videos().list(
                part="snippet,statistics,contentDetails",
                id=video_id
            ).execute()

            if not response["items"]:
                raise ValueError(f"Vídeo {video_id} não encontrado.")

            item = response["items"][0]
            snippet = item["snippet"]
            stats = item.get("statistics", {})

            return {
                "video_id": video_id,
                "title": snippet.get("title", ""),
                "description": snippet.get("description", ""),
                "channel": snippet.get("channelTitle", ""),
                "published_at": snippet.get("publishedAt", ""),
                "tags": snippet.get("tags", []),
                "view_count": int(stats.get("viewCount", 0)),
                "like_count": int(stats.get("likeCount", 0)),
                "comment_count": int(stats.get("commentCount", 0)),
            }
        except HttpError as e:
            logger.error(f"Erro na API do YouTube: {e}")
            raise

    def get_comments(self, video_id: str, use_cache: bool = True) -> dict:
        if use_cache:
            cached = self._cache_get(video_id)
            if cached:
                return cached

        logger.info(f"Coletando comentários do vídeo {video_id}")
        comments = []
        next_page_token = None

        try:
            while len(comments) < settings.max_comments_per_video:
                request = self.youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=settings.comments_per_page,
                    order="relevance",
                    pageToken=next_page_token,
                    textFormat="plainText",
                )
                response = request.execute()

                for item in response["items"]:
                    top = item["snippet"]["topLevelComment"]["snippet"]
                    comments.append({
                        "id": item["id"],
                        "text": top.get("textDisplay", ""),
                        "author": top.get("authorDisplayName", ""),
                        "like_count": top.get("likeCount", 0),
                        "reply_count": item["snippet"].get("totalReplyCount", 0),
                        "published_at": top.get("publishedAt", ""),
                    })

                next_page_token = response.get("nextPageToken")
                if not next_page_token:
                    break

        except HttpError as e:
            if "commentsDisabled" in str(e):
                logger.warning("Comentários desativados. Tentando scraper como fallback.")
                return self._fallback_scraper(video_id)
            raise

        result = {
            "video_id": video_id,
            "metadata": self.get_video_metadata(video_id),
            "comments": comments,
            "total_collected": len(comments),
        }

        self._cache_set(video_id, result)
        logger.success(f"{len(comments)} comentários coletados.")
        return result

    def _fallback_scraper(self, video_id: str) -> dict:
        from collector.mcp_playwright import PlaywrightScraper
        scraper = PlaywrightScraper()
        metadata = self.get_video_metadata(video_id)
        return scraper.get_comments(video_id, metadata)
