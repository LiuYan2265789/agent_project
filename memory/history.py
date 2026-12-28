import json
from threading import Lock

from langchain_core.tools import tool

from memory.working import terms


class HistoryReferences:
    def __init__(self):
        self.items = []
        self.lock = Lock()

    def page(self, turn, offset):
        with self.lock:
            return self._page(turn, offset)

    def _page(self, turn, offset):
        text = f"用户：{turn['query']}\n助手：{turn['answer']}"
        if offset < 0 or offset >= len(text):
            raise ValueError("历史原文偏移无效。")
        existing = next((item for item in self.items if item["turn_id"] == turn["id"] and item["offset"] == offset), None)
        if existing:
            return existing
        if len(self.items) >= 8:
            raise ValueError("本轮历史原文读取已达 8 页上限，请缩小范围或继续下一轮提问。")
        end = min(len(text), offset + 6000)
        item = {
            "ref": f"H{len(self.items) + 1}", "turn_id": turn["id"],
            "session_id": turn["session_id"], "created_at": turn["created_at"],
            "offset": offset, "next_offset": end if end < len(text) else None,
            "total_chars": len(text), "text": text[offset:end],
        }
        self.items.append(item)
        return item


def build_history_tools(store, session_id, references):
    scope = store.get_session(session_id)["scope"]

    @tool
    def search_history(query: str, current_session_only: bool = True) -> str:
        """检索完整历史问答，定位摘要遗漏的细节。返回记录 ID 和局部预览；需调用 read_history 读取原文。设 current_session_only=False 可查其他兼容文档范围的会话。"""
        rows = store.search_turns(query, scope, session_id if current_session_only else None)
        result = []
        for row in rows:
            text = f"用户：{row['query']}\n助手：{row['answer']}"
            positions = [text.lower().find(term) for term in terms(query) if term in text.lower()]
            start = max(0, min(positions, default=0) - 160)
            end = min(len(text), start + 700)
            result.append({"turn_id": row["id"], "created_at": row["created_at"], "preview": text[start:end], "preview_offset": start, "total_chars": len(text), "preview_only": True})
        return json.dumps(result, ensure_ascii=False)

    @tool
    def read_history(turn_id: int, offset: int = 0) -> str:
        """按记录 ID 读取历史原文，返回 [H编号]。每页最多 6000 字符；next_offset 非空时可以继续读取，不能把一页当作全部原文。"""
        try:
            return json.dumps(references.page(store.read_turn(turn_id, scope), offset), ensure_ascii=False)
        except ValueError as exc:
            return str(exc)

    return [search_history, read_history]
