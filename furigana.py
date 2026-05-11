from __future__ import annotations

import re

try:
    import fugashi
except Exception:  # pragma: no cover
    fugashi = None


KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")


class FuriganaEngine:
    def __init__(self) -> None:
        self._tagger = None
        if fugashi is None:
            return
        try:
            self._tagger = fugashi.Tagger()
        except Exception:
            # In packaged binaries MeCab may be missing; degrade gracefully.
            self._tagger = None

    @property
    def available(self) -> bool:
        return self._tagger is not None

    def annotate_inline(self, text: str) -> str:
        """
        Simple inline annotation like 漢字(かんじ).
        Returns empty string if fugashi is unavailable.
        """
        if self._tagger is None:
            return ""

        chunks: list[str] = []
        for token in self._tagger(text):
            surface = str(token.surface)
            reading = self._extract_reading(token)
            if not reading or not KANJI_RE.search(surface):
                chunks.append(surface)
                continue
            chunks.append(f"{surface}({reading})")
        return "".join(chunks)

    @staticmethod
    def _extract_reading(token) -> str:
        # Depending on the dictionary build, reading may use different feature keys.
        for attr in ("reading", "pron", "kana"):
            value = getattr(token.feature, attr, None)
            if isinstance(value, str) and value:
                return value
        return ""

