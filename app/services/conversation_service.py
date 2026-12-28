"""Local conversations. Provider calls run outside SQLite transactions."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import sqlite3
from uuid import uuid4

from app.core.config import CONVERSATION_DB_PATH, HISTORY_TURNS
from app.schemas.schemas import QuestionResponse


class MissingConversation(Exception):
    pass


class ConversationConflict(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connection():
    CONVERSATION_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CONVERSATION_DB_PATH)
    try:
        db.row_factory = sqlite3.Row
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY, title TEXT, document_ids TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                turn_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS turns (
                conversation_id TEXT REFERENCES conversations ON DELETE CASCADE,
                position INTEGER NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
                sources TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY (conversation_id, position)
            );
        """)
        with db:
            yield db
    finally:
        db.close()


def _summary(row):
    if row is None:
        raise MissingConversation
    data = dict(row)
    data["title"] = data["title"] or "New conversation"
    if data["document_ids"]:
        data["document_ids"] = json.loads(data["document_ids"])
    return data


def _get(db, key):
    return _summary(db.execute("SELECT * FROM conversations WHERE conversation_id=?", (key,)).fetchone())


def create(title, document_ids):
    key, now = str(uuid4()), _now()
    scope = json.dumps(list(dict.fromkeys(document_ids))) if document_ids else None
    with _connection() as db:
        db.execute("""INSERT INTO conversations
                      (conversation_id, title, document_ids, created_at, updated_at)
                      VALUES (?, ?, ?, ?, ?)""", (key, title, scope, now, now))
        return _get(db, key)


def summaries():
    with _connection() as db:
        return [_summary(row) for row in db.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC, conversation_id")]


def rename(key, title):
    with _connection() as db:
        db.execute("UPDATE conversations SET title=?, updated_at=? WHERE conversation_id=?",
                   (title, _now(), key))
        return _get(db, key)


def delete(key):
    with _connection() as db:
        if not db.execute("DELETE FROM conversations WHERE conversation_id=?", (key,)).rowcount:
            raise MissingConversation


def history(key):
    with _connection() as db:
        db.execute("BEGIN")
        data = _get(db, key)
        rows = db.execute("""SELECT question, answer, sources, created_at FROM turns
                             WHERE conversation_id=? ORDER BY position""", (key,))
        data["turns"] = [dict(row, sources=json.loads(row["sources"])) for row in rows]
        return data


def ask(key, question, document_ids, answer):
    with _connection() as db:
        db.execute("BEGIN")
        data = _get(db, key)
        scope = data["document_ids"]
        if document_ids is not None:
            if scope is None and data["turn_count"] == 0:
                scope = list(dict.fromkeys(document_ids))
            elif set(document_ids) != set(scope or []):
                raise ConversationConflict("Start a new conversation to change documents.")
        recent = db.execute("""SELECT question, answer FROM turns WHERE conversation_id=?
                               ORDER BY position DESC LIMIT ?""", (key, HISTORY_TURNS)).fetchall()

    result = QuestionResponse.model_validate(
        answer(question, document_ids=scope, history=recent[::-1]))
    with _connection() as db:
        now = _now()
        # A concurrent turn or deletion must never attach a stale response.
        saved = db.execute("""UPDATE conversations SET turn_count=turn_count+1,
                              title=COALESCE(title, ?), document_ids=?, updated_at=?
                              WHERE conversation_id=? AND turn_count=?""",
                           (" ".join(question.split())[:80], json.dumps(scope) if scope else None,
                            now, key, data["turn_count"]))
        if not saved.rowcount:
            _get(db, key)
            raise ConversationConflict("Conversation changed. Refresh before asking again.")
        sources = json.dumps([source.model_dump() for source in result.sources])
        db.execute("""INSERT INTO turns (conversation_id, position, question, answer, sources, created_at)
                      VALUES (?, ?, ?, ?, ?, ?)""",
                   (key, data["turn_count"] + 1, question, result.answer, sources, now))
    return result
