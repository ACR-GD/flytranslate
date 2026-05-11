from __future__ import annotations

from pathlib import Path


class CustomGlossary:
    """
    Glossaire local editable pour noms propres / titres de jeux.
    Format TSV: terme_jp<TAB>traduction_fr
    """

    def __init__(self, path: Path):
        self.path = path
        self._pairs: list[tuple[str, str]] = []

    def load(self) -> None:
        self._pairs.clear()
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            if "\t" not in raw:
                continue
            term, translation = raw.split("\t", 1)
            term = term.strip()
            translation = translation.strip()
            if term and translation:
                self._pairs.append((term, translation))

    def match_in_text(self, text: str, limit: int = 3) -> list[tuple[str, str]]:
        matches: list[tuple[str, str]] = []
        for term, translation in self._pairs:
            if term in text:
                matches.append((term, translation))
                if len(matches) >= limit:
                    break
        return matches

