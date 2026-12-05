"""Local sentence embeddings and a small persistent SQLite cosine index."""

from __future__ import annotations

import hashlib
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_FILES_APPROX_GB = 0.067
VENDOR = Path(__file__).resolve().parent / "_deps" / "fastembed"


class LocalVectorMemory:
    """Exact cosine search over locally encoded text, persisted in SQLite."""

    def __init__(self, db_path: str | Path, cache_dir: str | Path, *,
                 embedder_factory: Callable[..., Any] | None = None,
                 embedder: Any | None = None):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir)
        self.model_name = MODEL_NAME
        self._factory = embedder_factory
        self._embedder = embedder
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS vectors (
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                chunk INTEGER NOT NULL,
                text TEXT NOT NULL,
                vector BLOB NOT NULL,
                model TEXT NOT NULL,
                text_sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(kind, source, chunk)
            );
            CREATE INDEX IF NOT EXISTS idx_vectors_kind ON vectors(kind);
        """)
        self._db.commit()

    @staticmethod
    def _chunks(text: str, size: int = 1000, overlap: int = 120) -> list[str]:
        cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
        if not cleaned:
            return []
        chunks = []
        start = 0
        while start < len(cleaned) and len(chunks) < 10_000:
            end = min(len(cleaned), start + size)
            if end < len(cleaned):
                boundary = max(cleaned.rfind("\n", start, end), cleaned.rfind(". ", start, end))
                if boundary > start + size // 2:
                    end = boundary + 1
            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(cleaned):
                break
            start = max(start + 1, end - overlap)
        return chunks

    def _get_embedder(self, *, allow_download: bool = False):
        if self._embedder is not None:
            return self._embedder
        if self._factory is not None:
            self._embedder = self._factory(allow_download=allow_download)
            return self._embedder
        if VENDOR.is_dir() and str(VENDOR) not in sys.path:
            sys.path.insert(0, str(VENDOR))
        try:
            # Use the platform trust store (Windows roots) when a local TLS
            # inspection certificate is installed. Verification remains on.
            import truststore
            truststore.inject_into_ssl()
            from fastembed import TextEmbedding
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"FastEmbed cannot be imported: {exc}") from exc
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._embedder = TextEmbedding(model_name=MODEL_NAME, cache_dir=str(self.cache_dir),
                                       threads=2, cuda=False, local_files_only=not allow_download)
        return self._embedder

    def setup(self) -> dict[str, Any]:
        """Explicitly download and initialize this small public CPU model."""
        start = __import__("time").perf_counter()
        self._get_embedder(allow_download=True)
        probe = self._encode(["Frontier local embedding is ready."], query=False)
        return {"model": MODEL_NAME, "dimensions": int(len(probe[0])),
                "model_weights_approx_bytes": int(MODEL_FILES_APPROX_GB * 1_000_000_000),
                "cache_dir": str(self.cache_dir),
                "setup_seconds": __import__("time").perf_counter() - start,
                "device": "CPU", "downloads_after_setup": False}

    def check_local(self) -> None:
        """Load only a fully cached local model; never accesses the network."""
        self._get_embedder(allow_download=False)

    def _encode(self, texts: list[str], *, query: bool) -> list[np.ndarray]:
        if not texts:
            return []
        model = self._get_embedder(allow_download=False)
        source = model.query_embed(texts) if query else model.embed(texts, batch_size=16)
        vectors = [np.asarray(value, dtype=np.float32).reshape(-1) for value in source]
        if len(vectors) != len(texts) or any(not np.isfinite(vector).all() for vector in vectors):
            raise RuntimeError("embedding model returned invalid vectors")
        norms = [float(np.linalg.norm(vector)) for vector in vectors]
        if any(norm == 0 for norm in norms):
            raise RuntimeError("embedding model returned a zero-length vector")
        return [vector / norm for vector, norm in zip(vectors, norms)]

    def index(self, source: str, text: str, *, kind: str = "document") -> dict[str, Any]:
        if kind not in {"document", "memory"}:
            raise ValueError("vector source kind must be document or memory")
        if not isinstance(source, str) or not source.strip() or len(source) > 1000:
            raise ValueError("vector source must be a non-empty bounded identifier")
        if not isinstance(text, str) or len(text.encode("utf-8")) > 1_000_000:
            raise ValueError("vector text exceeds the 1 MB limit")
        chunks = self._chunks(text)
        vectors = self._encode(chunks, query=False)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._db:
            self._db.execute("DELETE FROM vectors WHERE kind=? AND source=?", (kind, source))
            self._db.executemany(
                "INSERT INTO vectors(kind,source,chunk,text,vector,model,text_sha256,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                [(kind, source, index, chunk, vector.astype("<f4", copy=False).tobytes(),
                  MODEL_NAME, digest, timestamp) for index, (chunk, vector) in enumerate(zip(chunks, vectors))])
        return {"source": source, "kind": kind, "chunks": len(chunks), "sha256": digest,
                "model": MODEL_NAME, "dimensions": int(len(vectors[0])) if vectors else 0}

    def search(self, query: str, *, limit: int = 5, kind: str | None = None) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return []
        if kind not in {None, "document", "memory"}:
            raise ValueError("vector kind must be document, memory, or None")
        if kind:
            rows = self._db.execute("SELECT kind,source,chunk,text,vector,model,text_sha256,updated_at FROM vectors WHERE kind=?",
                                    (kind,)).fetchall()
        else:
            rows = self._db.execute("SELECT kind,source,chunk,text,vector,model,text_sha256,updated_at FROM vectors").fetchall()
        if not rows:
            return []
        query_vector = self._encode([query[:4000]], query=True)[0]
        scored = []
        for row in rows:
            vector = np.frombuffer(row["vector"] if isinstance(row, sqlite3.Row) else row[4], dtype="<f4")
            if vector.shape != query_vector.shape:
                continue
            score = float(np.dot(query_vector, vector))
            scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        output = []
        for score, row in scored[:max(1, min(int(limit), 20))]:
            val = (lambda key, idx: row[key] if isinstance(row, sqlite3.Row) else row[idx])
            output.append({"kind": val("kind", 0), "source": val("source", 1),
                           "chunk": val("chunk", 2), "text": val("text", 3),
                           "score": score, "model": val("model", 5),
                           "sha256": val("text_sha256", 6), "indexed_at": val("updated_at", 7)})
        return output

    def count(self, kind: str | None = None) -> int:
        if kind:
            return int(self._db.execute("SELECT count(*) FROM vectors WHERE kind=?", (kind,)).fetchone()[0])
        return int(self._db.execute("SELECT count(*) FROM vectors").fetchone()[0])

    def delete_source(self, kind: str, source: str) -> int:
        """Delete vectors for one exact source without touching other indexed data."""
        if kind not in {"document", "memory"}:
            raise ValueError("vector source kind must be document or memory")
        if not isinstance(source, str) or not source.strip() or len(source) > 1000:
            raise ValueError("vector source must be a non-empty bounded identifier")
        with self._db:
            cursor = self._db.execute(
                "DELETE FROM vectors WHERE kind=? AND source=?", (kind, source)
            )
        return max(0, int(cursor.rowcount))

    def close(self) -> None:
        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
