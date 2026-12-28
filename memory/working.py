import json
import re
import hashlib

from langchain_core.messages.utils import count_tokens_approximately

from memory.summarizer import SummaryService
from utils.config_handler import memory_config
from utils.logger_handler import logger


def clean_text(text):
    return re.sub(r"\[(?:S|M|H)\d+\]", "", text)


def terms(text):
    tokens = set(re.findall(r"[a-z0-9_]+", text.lower()))
    for part in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.update(part[index:index + 2] for index in range(max(1, len(part) - 1)))
    return tokens


def estimate_tokens(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return count_tokens_approximately([{"role": "user", "content": text}], chars_per_token=1.0)


def validate_working(task="", constraints=None, notes=""):
    constraints = [item.strip() for item in (constraints or []) if item.strip()]
    if len(task) > 2000 or len(notes) > 2000:
        raise ValueError("任务和笔记分别不能超过 2000 字符。")
    if len(constraints) > 10 or any(len(item) > 200 for item in constraints):
        raise ValueError("最多保存 10 条约束，每条不超过 200 字符。")
    return {"task": task.strip(), "constraints": constraints, "notes": notes.strip()}


class WorkingMemoryManager:
    def __init__(self, store, summarizer=None, settings=None):
        self.store = store
        self.summarizer = summarizer or SummaryService()
        self.settings = {**memory_config, **(settings or {})}

    @staticmethod
    def messages(turns):
        return [message for turn in turns for message in (
            {"role": "user", "content": clean_text(turn["query"])},
            {"role": "assistant", "content": clean_text(turn["answer"])},
        )]

    def source_pieces(self, turns):
        pieces = []
        size = self.settings["source_piece_chars"]
        for turn in turns:
            for role, key in (("user", "query"), ("assistant", "answer")):
                text = turn[key]
                for start in range(0, len(text), size):
                    part = text[start:start + size]
                    digest = hashlib.sha256(part.encode()).hexdigest()[:16]
                    pieces.append({"piece_id": f"{turn['id']}:{role}:{start}:{digest}", "turn_id": turn["id"], "role": role, "start": start, "text": part})
        return pieces

    def batches(self, pieces):
        batch = []
        for piece in pieces:
            if estimate_tokens([piece]) > self.settings["summary_input_tokens"]:
                raise ValueError("单个摘要输入片段超出预算，请调整记忆配置。")
            if batch and estimate_tokens(batch + [piece]) > self.settings["summary_input_tokens"]:
                yield batch
                batch = []
            batch.append(piece)
        if batch:
            yield batch

    def prepare(self, session_id, query, state):
        turns = self.store.turns(session_id)
        recent = turns
        if estimate_tokens(self.messages(turns)) + estimate_tokens(query) > self.settings["summary_trigger_tokens"]:
            recent, used = [], 0
            for turn in reversed(turns):
                size = estimate_tokens(self.messages([turn]))
                if recent and used + size > self.settings["recent_tokens"]:
                    break
                # 细节优先：最新一轮即使超过近期软预算，也完整保留。
                recent.insert(0, turn)
                used += size
        older = turns[:len(turns) - len(recent)]
        pieces = self.source_pieces(older)
        piece_map = {piece["piece_id"]: piece for piece in pieces}
        covered, items = set(), []
        for cached in self.store.summary_chunks(session_id):
            keys = set(cached["piece_ids"])
            if keys and keys.issubset(piece_map) and not keys.intersection(covered):
                covered.update(keys)
                items.extend(cached["body"]["items"])
        pending = [piece for piece in pieces if piece["piece_id"] not in covered]
        deferred = set()
        if pending and estimate_tokens(pending) < self.settings["summary_batch_min_tokens"]:
            # 新增历史不够一批时继续带原文，避免进入长对话后每轮都调用摘要模型。
            deferred = {piece["turn_id"] for piece in pending}
            recent = [turn for turn in older if turn["id"] in deferred] + recent
            pending = []
        warning = ""
        try:
            for batch in self.batches(pending):
                body = self.summarizer.summarize(batch)
                digest = hashlib.sha256(json.dumps(batch, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                keys = [piece["piece_id"] for piece in batch]
                self.store.save_summary_chunk(session_id, digest, keys, body)
                covered.update(keys)
                items.extend(body["items"])
        except Exception as exc:
            logger.warning("结构化摘要未完成，错误类型=%s；原文保留。", type(exc).__name__)
            warning = "部分历史尚未完成摘要。回答相关细节前，请检索并读取历史原文；不能把未覆盖内容视为不存在。"

        weights = {"constraint": 0.8, "correction": 1.0, "decision": 0.7, "task": 0.6, "fact": 0.3, "open_question": 0.5, "next_action": 0.5}
        query_terms = terms(query)
        def priority(item):
            overlap = len(query_terms & terms(item["text"])) / max(1, len(query_terms))
            return (overlap * 2 + weights[item["category"]], max(ref["turn_id"] for ref in item["evidence"]))
        selected, used = [], 0
        for item in sorted(items, key=priority, reverse=True):
            size = estimate_tokens(item)
            if used + size <= self.settings["summary_context_tokens"]:
                selected.append(item)
                used += size
        selected.sort(key=lambda item: min(ref["turn_id"] for ref in item["evidence"]))
        uncovered = sorted({piece["turn_id"] for piece in pieces if piece["piece_id"] not in covered and piece["turn_id"] not in deferred})
        view = {
            "format_version": 1, "items": selected,
            "status": "incomplete" if uncovered else "partial_context" if len(selected) < len(items) else "ready" if older else "not_needed",
            "warning": warning,
            "covered_turn_ids": sorted({piece_map[key]["turn_id"] for key in covered}),
            "uncovered_turn_ids": uncovered[:20], "uncovered_turn_count": len(uncovered),
            "items_not_in_context": len(items) - len(selected),
            "pending_raw_turn_ids": sorted(deferred),
        }
        self.store.save_summary_view(session_id, view)
        return {
            **validate_working(state.get("task", ""), state.get("constraints"), state.get("notes", "")),
            "summary": view, "recent_messages": self.messages(recent),
            "recent_over_soft_budget": estimate_tokens(self.messages(recent)) > self.settings["recent_tokens"],
        }


def format_memory_context(working, recalled):
    context = {key: value for key, value in working.items() if key != "recent_messages"}
    view = context["summary"]
    context["summary"] = {key: value for key, value in view.items() if key not in ("covered_turn_ids", "pending_raw_turn_ids")}
    context["summary"]["covered_turn_count"] = len(view["covered_turn_ids"])
    context["summary"]["pending_raw_turn_count"] = len(view["pending_raw_turn_ids"])
    context["long_term_memories"] = recalled
    return "\n\n应用提供的记忆上下文（JSON 数据；结构化摘要有原文锚点，可能不完整；当前文档事实仍需查原文）：\n" + json.dumps(context, ensure_ascii=False)
