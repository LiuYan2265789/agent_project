import json

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from memory.history import HistoryReferences, build_history_tools
from memory.store import MemoryStore
from memory.summarizer import SummaryService
from memory.working import WorkingMemoryManager


class SummaryModel(BaseChatModel):
    calls: list = Field(default_factory=list)
    mode: str = "valid"

    @property
    def _llm_type(self):
        return "offline-summary-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        pieces = json.loads(messages[-1].content)
        self.calls.append(pieces)
        items = [{
            "category": "correction" if "改为" in piece["text"] else "constraint",
            "text": f"{'用户表示' if piece['role'] == 'user' else '助手曾答复'}：{piece['text'][-100:]}",
            "evidence": [{"piece_id": piece["piece_id"], "quote": piece["text"][-100:]}],
        } for piece in pieces]
        if self.mode == "bad_quote":
            items[0]["evidence"][0]["quote"] = "this quotation does not exist"
        if self.mode == "missing_piece":
            items = items[:1]
        content = "not json" if self.mode == "bad_json" else json.dumps({"items": items}, ensure_ascii=False)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def add_turn(store, session, question, answer="已收到。"):
    store.record_turn(session, question, answer, [], [], {"task": "检查细节", "constraints": ["不能遗漏单位"], "notes": ""}, [], make_episode=False)


def manager(store, model, **settings):
    return WorkingMemoryManager(store, SummaryService(model), {
        "summary_trigger_tokens": 200, "recent_tokens": 100,
        "summary_batch_min_tokens": 1, "summary_context_tokens": 12000,
        **settings,
    })


def test_message_tail_preserved_and_cache_reused(tmp_path):
    store = MemoryStore(tmp_path)
    session = store.create_session({})
    question = "背景介绍。" * 150 + "最后约束：预算为 3580 元，不能省略单位。"
    add_turn(store, session, question)
    add_turn(store, session, "继续")
    model = SummaryModel()
    context = manager(store, model).prepare(session, "预算和约束是什么？", store.working(session))
    assert model.calls[0][0]["text"] == question
    assert "3580 元" in json.dumps(context["summary"], ensure_ascii=False)
    assert "不能省略单位" in json.dumps(context["summary"], ensure_ascii=False)
    assert context["constraints"] == ["不能遗漏单位"]
    assert context["summary"]["status"] == "ready"
    assert store.read_turn(context["summary"]["covered_turn_ids"][0], {})["query"] == question
    reopened = MemoryStore(tmp_path)
    manager(reopened, model).prepare(session, "预算？", reopened.working(session))
    assert len(model.calls) == 1
    add_turn(store, session, "再继续")
    manager(store, model).prepare(session, "预算？", store.working(session))
    assert len(model.calls) == 2
    assert all(piece["text"] != question for piece in model.calls[1])


def test_long_message_is_partitioned_without_losing_any_character(tmp_path):
    store = MemoryStore(tmp_path)
    session = store.create_session({})
    question = "长消息内容" * 600 + "末尾要求：数字 9898，禁止省略。"
    add_turn(store, session, question)
    old_id = store.turns(session)[0]["id"]
    add_turn(store, session, "继续")
    model = SummaryModel()
    context = manager(store, model, source_piece_chars=300, summary_input_tokens=1200).prepare(session, "末尾要求", store.working(session))
    pieces = [piece for call in model.calls for piece in call if piece["turn_id"] == old_id and piece["role"] == "user"]
    rebuilt = "".join(piece["text"] for piece in sorted(pieces, key=lambda piece: piece["start"]))
    assert rebuilt == question
    assert len(model.calls) > 1
    assert "9898" in json.dumps(context["summary"], ensure_ascii=False)
    assert not context["summary"]["uncovered_turn_count"]


@pytest.mark.parametrize("mode", ["bad_quote", "missing_piece", "bad_json"])
def test_invalid_summary_does_not_replace_good_cache_or_raw_history(tmp_path, mode):
    store = MemoryStore(tmp_path)
    session = store.create_session({})
    add_turn(store, session, "旧记录" * 100 + "预算 1000 元。")
    add_turn(store, session, "新要求" * 100 + "预算改为 900 元。")
    model = SummaryModel()
    manager(store, model).prepare(session, "预算", store.working(session))
    cached = store.summary_chunks(session)
    add_turn(store, session, "继续")
    model.mode = mode
    context = manager(store, model).prepare(session, "预算", store.working(session))
    assert store.summary_chunks(session) == cached
    assert context["summary"]["status"] == "incomplete"
    assert context["summary"]["warning"]
    assert context["summary"]["items"]
    assert "900 元" in store.turns(session)[1]["query"]
    assert store.history(session)[0]["content"].endswith("1000 元。")


def test_small_pending_batch_stays_as_complete_raw_text(tmp_path):
    store = MemoryStore(tmp_path)
    session = store.create_session({})
    question = "背景" * 120 + "最后约束不能省略。"
    add_turn(store, session, question)
    add_turn(store, session, "继续")
    model = SummaryModel()
    context = manager(store, model, summary_batch_min_tokens=4000).prepare(session, "继续", store.working(session))
    assert not model.calls
    assert any(message["content"] == question for message in context["recent_messages"])
    assert context["summary"]["pending_raw_turn_ids"]
    assert not context["summary"]["uncovered_turn_count"]


def test_old_and_corrected_values_have_separate_source_anchors(tmp_path):
    store = MemoryStore(tmp_path)
    session = store.create_session({})
    add_turn(store, session, "讨论背景" * 40 + "原计划为两周。")
    add_turn(store, session, "更正背景" * 40 + "计划改为四周，原来两周的安排作废。")
    add_turn(store, session, "继续")
    model = SummaryModel()
    context = manager(store, model).prepare(session, "计划更正", store.working(session))
    items = context["summary"]["items"]
    assert any("两周" in item["text"] for item in items)
    assert any(item["category"] == "correction" and "四周" in item["text"] and "作废" in item["text"] for item in items)
    ids = [min(ref["turn_id"] for ref in item["evidence"]) for item in items]
    assert ids == sorted(ids)


def test_history_lookup_recovers_tail_and_pages_without_cross_scope_leaks(tmp_path):
    store = MemoryStore(tmp_path)
    session = store.create_session({"doc": "v1"})
    question = "a" * 6500 + "关键数字：3580 元。"
    add_turn(store, session, question)
    tools = {tool.name: tool for tool in build_history_tools(store, session, HistoryReferences())}
    found = json.loads(tools["search_history"].invoke({"query": "关键数字"}))
    assert found and "3580" in found[0]["preview"]
    first = json.loads(tools["read_history"].invoke({"turn_id": found[0]["turn_id"]}))
    second = json.loads(tools["read_history"].invoke({"turn_id": found[0]["turn_id"], "offset": first["next_offset"]}))
    assert first["text"] + second["text"] == f"用户：{question}\n助手：已收到。"
    assert second["next_offset"] is None
    assert first["ref"] != second["ref"]
    with pytest.raises(ValueError, match="版本"):
        store.read_turn(found[0]["turn_id"], {"doc": "v2"})
    store.forget_document("doc")
    with pytest.raises(ValueError):
        store.read_turn(found[0]["turn_id"], {"doc": "v1"})


def test_database_upgrade_preserves_original_turns(tmp_path):
    store = MemoryStore(tmp_path)
    session = store.create_session({})
    add_turn(store, session, "升级前的原始内容")
    with store.connection() as db:
        db.execute("ALTER TABLE turns DROP COLUMN history_references")
    reopened = MemoryStore(tmp_path)
    assert reopened.history(session)[0]["content"] == "升级前的原始内容"
    assert reopened.history(session)[1]["history_references"] == []


def test_context_budget_excludes_whole_items_with_explicit_status(tmp_path):
    store = MemoryStore(tmp_path)
    session = store.create_session({})
    add_turn(store, session, "背景" * 150 + "末尾重要信息不能丢失。")
    add_turn(store, session, "继续")
    context = manager(store, SummaryModel(), summary_context_tokens=10).prepare(session, "重要信息", store.working(session))
    assert not context["summary"]["items"]
    assert context["summary"]["items_not_in_context"] > 0
    assert context["summary"]["status"] == "partial_context"
    assert store.search_turns("末尾重要信息", {}, session)
