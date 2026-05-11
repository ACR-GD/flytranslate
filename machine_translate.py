from __future__ import annotations


class MachineTranslator:
    """Online translation via a Google Translate-style service (deep-translator)."""

    def __init__(self, source_lang: str = "ja", target_lang: str = "en"):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self._translator = None
        try:
            from deep_translator import GoogleTranslator

            self._translator = GoogleTranslator(source=source_lang, target=target_lang)
        except Exception:
            self._translator = None

    @property
    def available(self) -> bool:
        return self._translator is not None

    def translate(self, text: str) -> tuple[str | None, str]:
        """
        Returns (translation_or_None, error_or_empty_string).
        """
        text = text.strip()
        if not text:
            return "", ""

        if self._translator is None:
            return None, (
                "deep-translator unavailable. Run: pip install deep-translator"
            )

        try:
            out = self._translator.translate(text)
            return out if out else "", ""
        except Exception as exc:
            return None, f"translation failed: {exc}"
