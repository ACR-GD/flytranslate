from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DictionaryEntry:
    term: str
    reading: str | None
    gloss: str


class DictionaryLookup:
    """
    Minimal SQLite lookup for a JMdict-style dictionary.

    Expected schema:
      entries(term TEXT, reading TEXT, gloss TEXT)
    """

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")
        # Lookup runs from a worker thread.
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def lookup(self, text: str, limit: int = 3) -> list[DictionaryEntry]:
        if self.conn is None:
            raise RuntimeError("Dictionary not connected")

        query = """
            SELECT term, reading, gloss
            FROM entries
            WHERE term = ?
               OR reading = ?
               OR term LIKE ?
            LIMIT ?
        """
        like_term = f"{text}%"
        with self._lock:
            rows = self.conn.execute(query, (text, text, like_term, limit)).fetchall()
        return [
            DictionaryEntry(
                term=row["term"],
                reading=row["reading"],
                gloss=row["gloss"],
            )
            for row in rows
        ]
