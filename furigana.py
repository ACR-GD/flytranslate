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
            # En binaire packagé, MeCab peut etre absent.
            # On degrade proprement sans faire planter l'app.
            self._tagger = None

    @property
    def available(self) -> bool:
        return self._tagger is not None

    def annotate_inline(self, text: str) -> str:
        """
        Retourne une annotation simple style 漢字(かんじ).
        Si fugashi indisponible, renvoie une chaine vide.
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
        # Selon dict utilise, la lecture peut exister sous plusieurs noms.
        for attr in ("reading", "pron", "kana"):
            value = getattr(token.feature, attr, None)
            if isinstance(value, str) and value:
                return value
        return ""

