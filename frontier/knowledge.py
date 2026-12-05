"""Local lexical retrieval and explicit long-term memory using SQLite only."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "what", "where", "when", "why", "how", "which",
    "who", "whom", "whose", "my", "your", "our", "their", "user", "me", "it",
    "this", "that", "these", "those", "and", "or", "but", "in", "on", "at",
    "of", "for", "to", "from", "with", "as", "by", "about", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "there", "here",
    "have", "has", "had", "i", "we", "they", "he", "she", "them", "his", "her",
})
_NEGATION_RE = re.compile(
    r"(?i)\b(?:not|never|no|without|cannot|can['’]t|won['’]t|wouldn['’]t|"
    r"shouldn['’]t|mustn['’]t|don['’]t|doesn['’]t|didn['’]t|isn['’]t|"
    r"aren['’]t|wasn['’]t|weren['’]t|hasn['’]t|haven['’]t|hadn['’]t|couldn['’]t)\b|n't\b"
)


def _tokens(text: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"[\w-]{2,}", text, re.UNICODE)
            if word.casefold() not in _STOPWORDS}


def _score(query: set[str], text: str) -> int:
    words = _tokens(text)
    return sum(1 for term in query if term in words)


class LocalKnowledgeBase:
    """Explicitly indexed local text and user-saved memories; no embedding model."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                superseded_by INTEGER,
                superseded_at TEXT
            );
            CREATE TABLE IF NOT EXISTS documents (
                source TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );
        """)
        # Migrate databases created before memory correction was supported.
        columns = {row["name"] for row in self._db.execute("PRAGMA table_info(memories)")}
        if "superseded_by" not in columns:
            self._db.execute("ALTER TABLE memories ADD COLUMN superseded_by INTEGER")
        if "superseded_at" not in columns:
            self._db.execute("ALTER TABLE memories ADD COLUMN superseded_at TEXT")
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS memories_active_id ON memories(id) WHERE superseded_by IS NULL"
        )
        self._db.commit()

    def remember(self, text: str, *, source: str = "user") -> int:
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 20_000:
            raise ValueError("memory must contain 1 to 20,000 UTF-8 bytes")
        created = datetime.now(timezone.utc).isoformat()
        cursor = self._db.execute("INSERT INTO memories(text,source,created_at) VALUES(?,?,?)",
                                  (text.strip(), source[:200], created))
        self._db.commit()
        return int(cursor.lastrowid)

    def recall(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        terms = _tokens(query)
        if not terms:
            return []
        rows = self._db.execute(
            "SELECT id,text,source,created_at FROM memories "
            "WHERE superseded_by IS NULL ORDER BY id DESC LIMIT 5000"
        ).fetchall()
        found = [(score, row) for row in rows if (score := _score(terms, row["text"])) > 0]
        found.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
        return [{"id": row["id"], "text": row["text"], "source": row["source"],
                 "created_at": row["created_at"], "score": score}
                for score, row in found[:max(1, min(limit, 20))]]

    def get_memory(self, memory_id: int) -> dict[str, Any] | None:
        """Return one explicitly saved memory by its exact database ID."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise ValueError("memory ID must be a positive integer")
        row = self._db.execute(
            "SELECT id,text,source,created_at,superseded_by,superseded_at "
            "FROM memories WHERE id=?", (memory_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def _memory_key(text: str) -> str:
        return " ".join(text.split()).casefold()

    def supersede_memory(self, memory_id: int, replacement: str) -> dict[str, dict[str, Any]]:
        """Keep a corrected memory as history and make its replacement active atomically."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise ValueError("memory ID must be a positive integer")
        if not isinstance(replacement, str) or not replacement.strip() or len(replacement.strip().encode("utf-8")) > 20_000:
            raise ValueError("memory must contain 1 to 20,000 UTF-8 bytes")
        replacement = replacement.strip()
        replacement_key = self._memory_key(replacement)
        self._db.execute("BEGIN IMMEDIATE")
        try:
            row = self._db.execute(
                "SELECT id,text,source,created_at,superseded_by,superseded_at "
                "FROM memories WHERE id=?", (memory_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"no saved memory with ID #{memory_id}")
            if row["superseded_by"] is not None:
                raise ValueError(f"memory #{memory_id} has already been superseded")
            if replacement_key == self._memory_key(row["text"]):
                raise ValueError("replacement is identical to the current memory")
            active_rows = self._db.execute(
                "SELECT text FROM memories WHERE superseded_by IS NULL"
            ).fetchall()
            if any(self._memory_key(item["text"]) == replacement_key for item in active_rows):
                raise ValueError("an identical active memory already exists")

            created = datetime.now(timezone.utc).isoformat()
            cursor = self._db.execute(
                "INSERT INTO memories(text,source,created_at) VALUES(?,?,?)",
                (replacement, row["source"], created),
            )
            new_id = int(cursor.lastrowid)
            self._db.execute(
                "UPDATE memories SET superseded_by=?,superseded_at=? WHERE id=?",
                (new_id, created, memory_id),
            )
            new_row = self._db.execute(
                "SELECT id,text,source,created_at,superseded_by,superseded_at "
                "FROM memories WHERE id=?", (new_id,)
            ).fetchone()
            self._db.commit()
            return {"old": dict(row), "new": dict(new_row)}
        except Exception:
            self._db.rollback()
            raise

    def delete_memory(self, memory_id: int) -> dict[str, Any] | None:
        """Delete one memory by ID and return its former record, if present."""
        memory = self.get_memory(memory_id)
        if memory is None:
            return None
        self._db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        self._db.commit()
        return memory

    def index_text(self, source: str, text: str) -> str:
        if not isinstance(source, str) or not source.strip() or len(source) > 1000:
            raise ValueError("document source must be a non-empty relative path")
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 1_000_000:
            raise ValueError("document must contain 1 to 1,000,000 UTF-8 bytes")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._db.execute("INSERT INTO documents(source,text,sha256,indexed_at) VALUES(?,?,?,?) "
                         "ON CONFLICT(source) DO UPDATE SET text=excluded.text,sha256=excluded.sha256,indexed_at=excluded.indexed_at",
                         (source, text, digest, datetime.now(timezone.utc).isoformat()))
        self._db.commit()
        return digest

    def search_documents(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        terms = _tokens(query)
        if not terms:
            return []
        rows = self._db.execute("SELECT source,text,sha256,indexed_at FROM documents").fetchall()
        found = [(score, row) for row in rows if (score := _score(terms, row["text"])) > 0]
        found.sort(key=lambda item: (item[0], item[1]["indexed_at"]), reverse=True)
        output = []
        for score, row in found[:max(1, min(limit, 20))]:
            text = row["text"]
            first = min((text.casefold().find(term) for term in terms if text.casefold().find(term) >= 0), default=0)
            start = max(0, first - 250)
            output.append({"source": row["source"], "snippet": text[start:start + 1200],
                           "sha256": row["sha256"], "indexed_at": row["indexed_at"], "score": score})
        return output

    def get_document(self, source: str) -> dict[str, Any] | None:
        """Return the current indexed document metadata for exact source validation."""
        if not isinstance(source, str) or not source.strip() or len(source) > 1000:
            raise ValueError("document source must be a non-empty bounded path")
        row = self._db.execute(
            "SELECT source,text,sha256,indexed_at FROM documents WHERE source=?", (source,)
        ).fetchone()
        return dict(row) if row is not None else None

    def document_count(self) -> int:
        return int(self._db.execute("SELECT count(*) FROM documents").fetchone()[0])

    def memory_count(self) -> int:
        return int(self._db.execute("SELECT count(*) FROM memories").fetchone()[0])

    def active_memory_count(self) -> int:
        return int(self._db.execute(
            "SELECT count(*) FROM memories WHERE superseded_by IS NULL"
        ).fetchone()[0])

    def negation_conflicts(self, *, limit: int = 20, scan_limit: int = 500) -> list[dict[str, Any]]:
        """Find review-only pairs with identical content words and opposite negation.

        This deliberately narrow signal does not infer arbitrary factual conflicts.
        It examines only the newest bounded set of active, user-saved facts.
        """
        if (isinstance(limit, bool) or not isinstance(limit, int)
                or isinstance(scan_limit, bool) or not isinstance(scan_limit, int)):
            raise ValueError("limits must be integers")
        limit = max(0, min(limit, 100))
        scan_limit = max(0, min(scan_limit, 1000))
        if limit == 0 or scan_limit < 2:
            return []
        rows = self._db.execute(
            "SELECT id,text,source,created_at FROM memories "
            "WHERE superseded_by IS NULL ORDER BY id DESC LIMIT ?", (scan_limit,)
        ).fetchall()
        prepared = []
        for row in rows:
            text = row["text"]
            is_negated = bool(_NEGATION_RE.search(text))
            content_words = _tokens(_NEGATION_RE.sub(" ", text))
            if len(content_words) >= 2:
                prepared.append((dict(row), content_words, is_negated))
        conflicts = []
        for index, (first, words, polarity) in enumerate(prepared):
            for second, other_words, other_polarity in prepared[index + 1:]:
                if polarity != other_polarity and words == other_words:
                    conflicts.append({"first": first, "second": second,
                                      "reason": "same wording with different negation"})
                    if len(conflicts) >= limit:
                        return conflicts
        return conflicts

    def close(self) -> None:
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
