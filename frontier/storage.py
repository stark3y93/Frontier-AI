"""Local SQLite conversation history for Frontier AI."""

from __future__ import annotations

import sqlite3
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


_HISTORY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "our", "the", "their", "them", "this", "to", "was", "we",
    "what", "when", "where", "which", "who", "why", "with", "you", "your",
})
_HISTORY_SENSITIVE_QUERY = re.compile(
    r"\b(?:password|passwd|api[ _-]?key|access[ _-]?token|secret|credential|private key|"
    r"recovery code|seed phrase)\b", re.IGNORECASE)
_HISTORY_SENSITIVE_CONTENT = re.compile(
    r"(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer\s+[A-Za-z0-9._~+/-]{12,}|"
    r"\b(?:api[ _-]?key|access[ _-]?token|client[ _-]?secret|password|passwd|credential)"
    r"\b\s*(?::|=|\bis\b)\s*['\"]?[A-Za-z0-9_./+=-]{6,}|"
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,})\b)", re.IGNORECASE)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredMessage:
    id: int
    conversation_id: str
    role: str
    content: str
    model: str | None
    created_at: str


class ConversationStore:
    """SQLite store; callers choose an explicit local database path."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('system','user','assistant','tool')),
                content TEXT NOT NULL,
                model TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS messages_by_conversation
                ON messages(conversation_id, id);
        """)
        self._history_search_available = self._initialize_history_search()
        self._db.commit()

    def _initialize_history_search(self) -> bool:
        """Create a local FTS index for user/assistant history; preserve old app startup if unavailable."""
        try:
            existed = self._db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_fts'"
            ).fetchone() is not None
            self._db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS conversation_fts USING fts5("
                "content,title,conversation_id UNINDEXED,role UNINDEXED,created_at UNINDEXED)"
            )
            self._db.executescript("""
                CREATE TRIGGER IF NOT EXISTS messages_fts_after_insert
                AFTER INSERT ON messages
                WHEN new.role IN ('user','assistant')
                BEGIN
                    INSERT INTO conversation_fts(rowid,content,title,conversation_id,role,created_at)
                    SELECT new.id,new.content,c.title,new.conversation_id,new.role,new.created_at
                    FROM conversations AS c WHERE c.id=new.conversation_id;
                END;
                CREATE TRIGGER IF NOT EXISTS messages_fts_after_delete
                AFTER DELETE ON messages
                BEGIN
                    DELETE FROM conversation_fts WHERE rowid=old.id;
                END;
                CREATE TRIGGER IF NOT EXISTS messages_fts_after_update
                AFTER UPDATE ON messages
                BEGIN
                    DELETE FROM conversation_fts WHERE rowid=old.id;
                    INSERT INTO conversation_fts(rowid,content,title,conversation_id,role,created_at)
                    SELECT new.id,new.content,c.title,new.conversation_id,new.role,new.created_at
                    FROM conversations AS c WHERE c.id=new.conversation_id
                      AND new.role IN ('user','assistant');
                END;
            """)
            if not existed:
                self._db.execute(
                    "INSERT INTO conversation_fts(rowid,content,title,conversation_id,role,created_at) "
                    "SELECT m.id,m.content,c.title,m.conversation_id,m.role,m.created_at "
                    "FROM messages AS m JOIN conversations AS c ON c.id=m.conversation_id "
                    "WHERE m.role IN ('user','assistant')"
                )
            return True
        except sqlite3.OperationalError:
            # FTS5 is optional in system SQLite builds. Keep conversation storage usable.
            return False

    def create_conversation(self, title: str = "New conversation") -> str:
        conversation_id, now = uuid.uuid4().hex, _now()
        self._db.execute(
            "INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)",
            (conversation_id, title.strip() or "New conversation", now, now),
        )
        self._db.commit()
        return conversation_id

    def append_message(self, conversation_id: str, role: str, content: str,
                       model: str | None = None) -> int:
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("unsupported message role")
        if not isinstance(content, str):
            raise ValueError("message content must be text")
        if not self._db.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone():
            raise KeyError(f"unknown conversation: {conversation_id}")
        now = _now()
        cur = self._db.execute(
            "INSERT INTO messages(conversation_id,role,content,model,created_at) VALUES(?,?,?,?,?)",
            (conversation_id, role, content, model, now),
        )
        self._db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, conversation_id))
        self._db.commit()
        return int(cur.lastrowid)

    def list_conversations(self, limit: int = 100) -> list[Conversation]:
        rows = self._db.execute(
            "SELECT id,title,created_at,updated_at FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (max(1, min(int(limit), 1000)),),
        ).fetchall()
        return [Conversation(**dict(row)) for row in rows]

    def get_messages(self, conversation_id: str) -> list[StoredMessage]:
        rows = self._db.execute(
            "SELECT id,conversation_id,role,content,model,created_at FROM messages WHERE conversation_id=? ORDER BY id",
            (conversation_id,),
        ).fetchall()
        return [StoredMessage(**dict(row)) for row in rows]

    def search_history(self, query: str, *, limit: int = 3,
                       exclude_conversation_id: str | None = None) -> list[dict]:
        """Find dated user/assistant episodes without exposing tool/system messages or credential queries."""
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            return []
        if not self._history_search_available or _HISTORY_SENSITIVE_QUERY.search(query):
            return []
        terms = [word.casefold() for word in re.findall(r"[\w-]{2,}", query, re.UNICODE)
                 if word.casefold() not in _HISTORY_STOPWORDS][:24]
        if not terms:
            return []
        match_expression = " OR ".join('"' + word.replace('"', '""') + '"' for word in terms)
        params: list[object] = [match_expression]
        exclusion = ""
        if exclude_conversation_id:
            exclusion = " AND f.conversation_id<>?"
            params.append(exclude_conversation_id)
        requested = max(1, min(int(limit), 5))
        params.append(min(30, requested * 5))
        hits = self._db.execute(
            "SELECT f.rowid AS message_id,f.conversation_id,f.role,f.content,f.created_at,"
            "c.title,bm25(conversation_fts,1.0,0.35) AS relevance "
            "FROM conversation_fts AS f JOIN conversations AS c ON c.id=f.conversation_id "
            "WHERE conversation_fts MATCH ?" + exclusion +
            " ORDER BY relevance ASC,f.created_at DESC LIMIT ?", params
        ).fetchall()
        output: list[dict] = []
        seen_conversations: set[str] = set()
        for hit in hits:
            conversation_id = hit["conversation_id"]
            if conversation_id in seen_conversations:
                continue
            hit_id = int(hit["message_id"])
            user = self._db.execute(
                "SELECT id,content,created_at FROM messages WHERE conversation_id=? "
                "AND role='user' AND id<=? ORDER BY id DESC LIMIT 1",
                (conversation_id, hit_id),
            ).fetchone()
            if user is None:
                continue
            assistant = self._db.execute(
                "SELECT id,content,created_at FROM messages WHERE conversation_id=? "
                "AND role='assistant' AND id>? ORDER BY id LIMIT 1",
                (conversation_id, int(user["id"])),
            ).fetchone()
            if assistant is None:
                continue
            user_text, assistant_text = str(user["content"]), str(assistant["content"])
            if _HISTORY_SENSITIVE_CONTENT.search(user_text + "\n" + assistant_text):
                continue
            seen_conversations.add(conversation_id)
            output.append({
                "source": f"conversation/{conversation_id}",
                "conversation_id": conversation_id,
                "title": hit["title"],
                "created_at": assistant["created_at"],
                "message_id": hit_id,
                "matched_role": hit["role"],
                "user_text": user_text[:1200],
                "assistant_text": assistant_text[:1200],
                "relevance": float(hit["relevance"]),
            })
            if len(output) >= requested:
                break
        return output

    def close(self) -> None:
        self._db.close()
