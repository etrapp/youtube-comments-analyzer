import re
import emoji
from langdetect import detect, LangDetectException
from loguru import logger
from typing import List


SPAM_PATTERNS = [
    r"http[s]?://\S+",
    r"(subscribe|inscreva).{0,20}channel",
    r"(.)\1{4,}",
    r"^[\W\d\s]{0,5}$",
]


class CommentCleaner:
    def __init__(self, target_language: str = "pt"):
        self.target_language = target_language
        self.spam_re = [re.compile(p, re.IGNORECASE) for p in SPAM_PATTERNS]

    def _is_spam(self, text: str) -> bool:
        if len(text.split()) < 3:
            return True
        for pattern in self.spam_re:
            if pattern.search(text):
                return True
        return False

    def _normalize(self, text: str) -> str:
        text = emoji.demojize(text, language="pt")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _detect_language(self, text: str) -> str:
        try:
            return detect(text)
        except LangDetectException:
            return "unknown"

    def clean(self, comments: List[dict], filter_language: bool = True) -> List[dict]:
        cleaned = []
        removed_spam = 0
        removed_lang = 0

        for comment in comments:
            text = comment.get("text", "")
            normalized = self._normalize(text)

            if self._is_spam(normalized):
                removed_spam += 1
                continue

            lang = self._detect_language(normalized)

            if filter_language and lang != self.target_language:
                removed_lang += 1
                continue

            cleaned.append({**comment, "text": normalized, "language": lang})

        logger.info(
            f"Limpeza: {len(cleaned)} válidos | "
            f"{removed_spam} spam | "
            f"{removed_lang} idioma diferente"
        )
        return cleaned
