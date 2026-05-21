from playwright.sync_api import sync_playwright
from loguru import logger
import time


class PlaywrightScraper:
    def get_comments(self, video_id: str, metadata, max_scrolls: int = 20) -> dict:
        url = f"https://www.youtube.com/watch?v={video_id}"
        comments = []

        logger.info(f"Iniciando scraping via Playwright para {video_id}")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                )
            )
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_selector("#comments", timeout=15000)
            time.sleep(2)

            for _ in range(max_scrolls):
                page.keyboard.press("End")
                time.sleep(1.5)

            elements = page.query_selector_all("#content-text")
            for el in elements:
                text = el.inner_text().strip()
                if text:
                    comments.append({
                        "id": None,
                        "text": text,
                        "author": "unknown",
                        "like_count": 0,
                        "reply_count": 0,
                        "published_at": None,
                    })

            browser.close()

        logger.success(f"Playwright coletou {len(comments)} comentários.")

        return {
            "video_id": video_id,
            "metadata": metadata,
            "comments": comments,
            "total_collected": len(comments),
            "source": "playwright",
        }
