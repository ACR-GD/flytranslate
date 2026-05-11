from __future__ import annotations

import re

# Hiragana, Katakana, half-width Katakana, CJK punctuation/symbols (e.g. 々),
# Extension A + core Unified, compatibility ideographs, rare Extension B/C (surrogate pairs as single chars in Python 3).
_JAPANESE_CHARS = re.compile(
    r"[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF"
    r"\u32D0-\u32FF\u3300-\u33FF\uFF66-\uFF9F"
    r"\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"
    r"\U00020000-\U0002EBEF\U00030000-\U000323AF]"
)
_NOISE_CHARS = re.compile(r"[・･·\-\—\―\~\〜\.\,\!\?\:\;\(\)\[\]\{\}「」『』【】]")


def japanese_char_count(text: str) -> int:
    return len(_JAPANESE_CHARS.findall(text))


def has_meaningful_japanese(text: str, min_chars: int = 2) -> bool:
    return japanese_char_count(text) >= min_chars


def extract_japanese_segments(text: str) -> str:
    """
    Elimine les mots/blocs sans aucun caractere japonais (ex. BIWEEKLY, 290yen en ASCII).
    Conserve espaces entre morceaux utiles.
    """
    if not text:
        return ""

    chunks: list[str] = []
    for part in re.split(r"\s+", text.strip()):
        if not part:
            continue
        if japanese_char_count(part) > 0:
            chunks.append(part)

    return " ".join(chunks)


def canonicalize_japanese_text(text: str) -> str:
    """
    Forme canonique pour comparer les frames OCR:
    - supprime espaces et ponctuation decorative
    - garde seulement l'information utile pour detecter un vrai changement de dialogue
    """
    if not text:
        return ""
    compact = "".join(text.split())
    compact = _NOISE_CHARS.sub("", compact)
    return compact
