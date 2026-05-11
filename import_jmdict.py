from __future__ import annotations

import argparse
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convertit JMdict XML en base SQLite compatible FlyTranslate."
    )
    parser.add_argument("xml_path", type=Path, help="Chemin vers JMdict XML")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("db/jmdict.db"),
        help="Chemin de sortie SQLite (defaut: db/jmdict.db)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Nombre max d'entrees a importer (0 = tout)",
    )
    return parser.parse_args()


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS entries;
        CREATE TABLE entries (
            term TEXT NOT NULL,
            reading TEXT,
            gloss_fr TEXT NOT NULL
        );
        CREATE INDEX idx_entries_term ON entries(term);
        CREATE INDEX idx_entries_reading ON entries(reading);
        """
    )


def get_first_text(parent: ET.Element, path: str) -> str | None:
    node = parent.find(path)
    if node is None or node.text is None:
        return None
    value = node.text.strip()
    return value if value else None


def iter_rows(xml_path: Path):
    # Strategie streaming pour eviter de charger tout le XML en memoire.
    context = ET.iterparse(xml_path, events=("end",))
    for _, elem in context:
        if elem.tag != "entry":
            continue

        keb = get_first_text(elem, "./k_ele/keb")
        reb = get_first_text(elem, "./r_ele/reb")

        glosses: list[str] = []
        for sense in elem.findall("./sense"):
            for gloss in sense.findall("./gloss"):
                lang = gloss.attrib.get("{http://www.w3.org/XML/1998/namespace}lang")
                if lang == "fre" and gloss.text:
                    text = gloss.text.strip()
                    if text:
                        glosses.append(text)

        if glosses:
            term = keb or reb
            if term:
                yield term, reb, "; ".join(glosses)

        elem.clear()


def import_xml_to_sqlite(xml_path: Path, output_db: Path, limit: int = 0) -> int:
    if not xml_path.exists():
        raise FileNotFoundError(f"XML not found: {xml_path}")

    output_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(output_db)
    try:
        ensure_schema(conn)
        batch: list[tuple[str, str | None, str]] = []
        imported = 0

        for term, reading, gloss_fr in iter_rows(xml_path):
            batch.append((term, reading, gloss_fr))
            if len(batch) >= 1000:
                conn.executemany(
                    "INSERT INTO entries(term, reading, gloss_fr) VALUES (?, ?, ?)",
                    batch,
                )
                conn.commit()
                imported += len(batch)
                batch.clear()

                if limit and imported >= limit:
                    return limit

            if limit and imported + len(batch) >= limit:
                remaining = limit - imported
                conn.executemany(
                    "INSERT INTO entries(term, reading, gloss_fr) VALUES (?, ?, ?)",
                    batch[:remaining],
                )
                conn.commit()
                return limit

        if batch:
            conn.executemany(
                "INSERT INTO entries(term, reading, gloss_fr) VALUES (?, ?, ?)", batch
            )
            conn.commit()
            imported += len(batch)
        return imported
    finally:
        conn.close()


def main() -> None:
    args = parse_args()
    count = import_xml_to_sqlite(args.xml_path, args.output, args.limit)
    print(f"Import termine: {count} entrees -> {args.output}")


if __name__ == "__main__":
    main()

