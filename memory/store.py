import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from memory.working import clean_text, terms, validate_working
from utils.path_tool import get_abs_path


KINDS = {"semantic": "语义记忆", "episodic": "情景记忆", "procedural": "程序性记忆"}
CHINA_TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class MemoryStore:
    """单人本地 SQLite 记忆：会话、工作状态及三类长期记忆。"""

    def __init__(self, root=None):
        self.path = Path(root or get_abs_path("")) / "data/memory.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, scope TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    query TEXT NOT NULL, answer TEXT NOT NULL, sources TEXT NOT NULL,
                    memory_references TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS working (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    task TEXT NOT NULL DEFAULT '', constraints TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '', summary TEXT NOT NULL DEFAULT '',
                    revision INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN ('semantic','episodic','procedural')),
                    title TEXT NOT NULL, content TEXT NOT NULL, importance INTEGER NOT NULL,
                    scope TEXT NOT NULL, origin TEXT NOT NULL, session_id TEXT,
                    source_turn_id INTEGER REFERENCES turns(id) ON DELETE SET NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE UNIQUE INDEX IF NOT EXISTS memory_profile_title ON memories(kind, title)
                    WHERE kind IN ('semantic','procedural');
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS summary_chunks (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    input_hash TEXT NOT NULL, piece_ids TEXT NOT NULL, body TEXT NOT NULL,
                    created_at TEXT NOT NULL, UNIQUE(session_id, input_hash));
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(turns)")}
            if "history_references" not in columns:
                db.execute("ALTER TABLE turns ADD COLUMN history_references TEXT NOT NULL DEFAULT '[]'")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _memory(row):
        return {**dict(row), "scope": json.loads(row["scope"])}

    def create_session(self, scope):
        session_id = uuid4().hex
        stamp = now()
        with self.connection() as db:
            db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, ?)", (session_id, "新对话", encode(scope), stamp, stamp))
            db.execute("INSERT INTO working(session_id) VALUES (?)", (session_id,))
        return session_id

    def list_sessions(self, scope):
        with self.connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM sessions WHERE scope=? ORDER BY updated_at DESC", (encode(scope),))]

    def get_session(self, session_id):
        with self.connection() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise ValueError("会话不存在，请开启新对话。")
        return {**dict(row), "scope": json.loads(row["scope"])}

    def delete_session(self, session_id):
        with self.connection() as db:
            db.execute("DELETE FROM memories WHERE kind='episodic' AND session_id=?", (session_id,))
            db.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    def history(self, session_id):
        with self.connection() as db:
            rows = db.execute("SELECT * FROM turns WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        messages = []
        for row in rows:
            messages.extend([
                {"role": "user", "content": row["query"]},
                {"role": "assistant", "content": row["answer"], "sources": json.loads(row["sources"]), "memory_references": json.loads(row["memory_references"]), "history_references": json.loads(row["history_references"])},
            ])
        return messages

    def turns(self, session_id):
        with self.connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM turns WHERE session_id=? ORDER BY id", (session_id,))]

    def read_turn(self, turn_id, scope):
        with self.connection() as db:
            row = db.execute("SELECT t.*, s.scope FROM turns t JOIN sessions s ON s.id=t.session_id WHERE t.id=?", (turn_id,)).fetchone()
        if row is None or any(scope.get(key) != value for key, value in json.loads(row["scope"]).items()):
            raise ValueError("该历史记录不存在，或不在当前文档版本范围内。")
        return dict(row)

    def search_turns(self, query, scope, session_id=None, limit=5):
        with self.connection() as db:
            rows = db.execute("SELECT t.*, s.scope FROM turns t JOIN sessions s ON s.id=t.session_id WHERE (? IS NULL OR t.session_id=?) ORDER BY t.id DESC", (session_id, session_id)).fetchall()
        query_terms = terms(query)
        ranked = []
        for row in rows:
            if any(scope.get(key) != value for key, value in json.loads(row["scope"]).items()):
                continue
            overlap = len(query_terms & terms(row["query"] + " " + row["answer"]))
            if overlap or not query_terms:
                ranked.append((overlap, row["id"], dict(row)))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked[:limit]]

    def summary_chunks(self, session_id):
        with self.connection() as db:
            rows = db.execute("SELECT * FROM summary_chunks WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        return [{**dict(row), "piece_ids": json.loads(row["piece_ids"]), "body": json.loads(row["body"])} for row in rows]

    def save_summary_chunk(self, session_id, input_hash, piece_ids, body):
        with self.connection() as db:
            db.execute("INSERT OR IGNORE INTO summary_chunks(session_id, input_hash, piece_ids, body, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, input_hash, encode(piece_ids), encode(body), now()))

    def save_summary_view(self, session_id, view):
        with self.connection() as db:
            db.execute("UPDATE working SET summary=? WHERE session_id=?", (encode(view), session_id))

    def working(self, session_id):
        with self.connection() as db:
            row = db.execute("SELECT * FROM working WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            raise ValueError("会话不存在。")
        return {**dict(row), "constraints": json.loads(row["constraints"])}

    def update_working(self, session_id, task, constraints, notes):
        state = validate_working(task, constraints, notes)
        with self.connection() as db:
            db.execute("UPDATE working SET task=?, constraints=?, notes=?, revision=revision+1 WHERE session_id=?", (state["task"], encode(state["constraints"]), state["notes"], session_id))

    def record_episodes(self):
        with self.connection() as db:
            row = db.execute("SELECT value FROM settings WHERE key='record_episodes'").fetchone()
        return row is None or row["value"] == "true"

    def set_record_episodes(self, enabled):
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES ('record_episodes', ?)", ("true" if enabled else "false",))

    def list_memories(self, kind=None):
        with self.connection() as db:
            rows = db.execute("SELECT * FROM memories WHERE (? IS NULL OR kind=?) ORDER BY updated_at DESC", (kind, kind)).fetchall()
        return [self._memory(row) for row in rows]

    def read_memory(self, memory_id, scope):
        with self.connection() as db:
            row = db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None or any(scope.get(key) != value for key, value in json.loads(row["scope"]).items()):
            raise ValueError("该记忆不存在，或不在当前文档版本范围内。")
        return self._memory(row)

    def save_memory(self, kind, title, content, importance=3, scope=None, origin="manual", session_id=None):
        title, content = title.strip(), content.strip()
        if kind not in KINDS or not title or not content:
            raise ValueError("请选择有效类型并填写标题和内容。")
        if len(title) > 120 or len(content) > 10000 or not 1 <= importance <= 5:
            raise ValueError("标题上限 120 字符，内容上限 10000 字符，重要程度为 1–5。")
        with self.connection() as db:
            existing = db.execute("SELECT id FROM memories WHERE kind=? AND title=?", (kind, title)).fetchone() if kind != "episodic" else None
            memory_id = existing["id"] if existing else uuid4().hex
            stamp = now()
            db.execute("""INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                ON CONFLICT(id) DO UPDATE SET content=excluded.content, importance=excluded.importance,
                    scope=excluded.scope, origin=excluded.origin, session_id=excluded.session_id, updated_at=excluded.updated_at""",
                (memory_id, kind, title, content, importance, encode(scope or {}), origin, session_id, stamp, stamp))
            row = db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return self._memory(row)

    def edit_memory(self, memory_id, title, content, importance):
        if not title.strip() or not content.strip() or len(title) > 120 or len(content) > 10000 or not 1 <= importance <= 5:
            raise ValueError("标题或内容为空、超过长度上限，或重要程度无效。")
        with self.connection() as db:
            try:
                db.execute("UPDATE memories SET title=?, content=?, importance=?, origin='user_edit', updated_at=? WHERE id=?", (title.strip(), content.strip(), importance, now(), memory_id))
            except sqlite3.IntegrityError as exc:
                raise ValueError("该类型已有同名记忆，请修改标题或编辑已有条目。") from exc

    def delete_memory(self, memory_id):
        with self.connection() as db:
            db.execute("DELETE FROM memories WHERE id=?", (memory_id,))

    def forget_document(self, document_id):
        """文档删除时清理关联会话与记忆，避免从历史副本继续召回。"""
        with self.connection() as db:
            for row in db.execute("SELECT id, scope FROM memories").fetchall():
                if document_id in json.loads(row["scope"]):
                    db.execute("DELETE FROM memories WHERE id=?", (row["id"],))
            for row in db.execute("SELECT id, scope FROM sessions").fetchall():
                if document_id in json.loads(row["scope"]):
                    db.execute("DELETE FROM sessions WHERE id=?", (row["id"],))

    def search(self, query, scope, kind=None, limit=5, include_profiles=False):
        query_terms = terms(query)
        history_request = any(word in query for word in ("上次", "之前", "历史", "最近", "做过", "今天", "昨天", "前天"))
        requested_date = None
        for word, days in (("前天", 2), ("昨天", 1), ("今天", 0)):
            if word in query:
                requested_date = (datetime.now(CHINA_TZ) - timedelta(days=days)).date()
                break
        ranked = []
        for item in self.list_memories(kind):
            if any(scope.get(doc_id) != version for doc_id, version in item["scope"].items()):
                continue
            stamp = datetime.fromisoformat(item["updated_at"])
            event_time = datetime.fromisoformat(item["created_at"])
            if item["kind"] == "episodic" and requested_date and event_time.astimezone(CHINA_TZ).date() != requested_date:
                continue
            content_terms = terms(item["title"] + " " + item["content"])
            overlap = len(query_terms & content_terms) / max(1, len(query_terms))
            profile = include_profiles and item["kind"] in ("semantic", "procedural") and not item["scope"]
            if not overlap and not profile and not (history_request and item["kind"] == "episodic"):
                continue
            age_days = max(0, (datetime.now(timezone.utc) - stamp).total_seconds() / 86400)
            score = overlap * 4 + item["importance"] * 0.1 + 0.2 / (1 + age_days)
            ranked.append((score, item["updated_at"], item))
        ranked.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [entry[2] for entry in ranked[:limit]]

    def record_turn(self, session_id, query, answer, sources, memory_references, working, tools, make_episode=True, history_references=None):
        session = self.get_session(session_id)
        context = validate_working(working.get("task", ""), working.get("constraints"), working.get("notes", ""))
        stamp = now()
        with self.connection() as db:
            cursor = db.execute("INSERT INTO turns(session_id, query, answer, sources, memory_references, history_references, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, query, answer, encode(sources), encode(memory_references), encode(history_references or []), stamp))
            title = query[:60] if session["title"] == "新对话" else session["title"]
            db.execute("UPDATE sessions SET title=?, updated_at=? WHERE id=?", (title, stamp, session_id))
            db.execute("UPDATE working SET task=?, constraints=?, notes=?, revision=revision+1 WHERE session_id=?",
                (context["task"], encode(context["constraints"]), context["notes"], session_id))
            if make_episode and self.record_episodes():
                names = ', '.join(dict.fromkeys(source['source'] for source in sources))
                content = f"用户任务：{clean_text(query)[:2000]}\n操作：{', '.join(tools) or '直接答复'}\n资料：{names or '未读取文档'}\n处理结果：{clean_text(answer)[:6000]}\n状态：已生成答复，未经用户确认。"
                db.execute("INSERT INTO memories VALUES (?, 'episodic', ?, ?, 3, ?, 'conversation', ?, ?, ?, ?)",
                    (uuid4().hex, query[:120], content, encode(session["scope"]), session_id, cursor.lastrowid, stamp, stamp))
