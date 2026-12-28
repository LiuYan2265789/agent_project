import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agent.react_agent import ReactAgent
from agent.tools import build_document_tools
from memory.store import MemoryStore
from rag.rag_service import RagService


class ScriptedModel(BaseChatModel):
    responses: list[AIMessage]
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "offline-scripted-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def test_agent_runs_real_tool_and_passes_history(store):
    record = store.ingest("plan.txt", b"Phase one takes two weeks.")
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "search_documents", "args": {"query": "phase one duration"}, "id": "search-1", "type": "tool_call"}]),
        AIMessage(content="第一阶段需要两周。[S1]"),
    ])
    history = [{"role": "user", "content": "第一阶段是什么？"}, {"role": "assistant", "content": "第一阶段是基础功能。[S8]"}]
    result = ReactAgent(RagService(store), model).answer("需要多久？", history, [record["document_id"]])
    assert result["content"] == "第一阶段需要两周。[S1]"
    assert result["sources"][0]["source"] == "plan.txt"
    assert "two weeks" in result["sources"][0]["text"]
    assert any(message.content == "第一阶段是什么？" for message in model.calls[0])
    assert any(message.content == "需要多久？" for message in model.calls[0])
    assert not any("[S8]" in str(message.content) for message in model.calls[0])
    assert any(isinstance(message, ToolMessage) for message in model.calls[-1])


def test_unknown_citation_is_rejected(store):
    record = store.ingest("plan.txt", b"two weeks")
    model = ScriptedModel(responses=[AIMessage(content="需要两周。[S99]")])
    result = ReactAgent(RagService(store), model).answer("多久？", [], [record["document_id"]])
    assert "无法核对" in result["content"]
    assert "S99" not in result["content"]


def test_empty_scope_does_not_initialize_cloud_model(store):
    assert ReactAgent(RagService(store)).answer("hello", [], []) == {"content": "请先上传并选择至少一份文档。", "sources": []}


def test_full_read_evidence_and_scope(store):
    first = store.ingest("first.md", b"opening and ending")
    second = store.ingest("second.md", b"private second document")
    sources = []
    tools = {tool.name: tool for tool in build_document_tools(RagService(store), [first["document_id"]], sources)}
    listed = json.loads(tools["list_documents"].invoke({}))
    assert [item["name"] for item in listed] == ["first.md"]
    full = json.loads(tools["read_document"].invoke({"document_id": first["document_id"]}))
    assert full["evidence"][0]["text"] == "opening and ending"
    assert "范围" in tools["read_document"].invoke({"document_id": second["document_id"]})
    assert len(sources) == 1


def test_agent_remembers_preference_and_uses_it_in_new_session(store):
    memory = MemoryStore(store.root)
    session = memory.create_session({})
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "remember_memory", "args": {"kind": "semantic", "title": "回答风格", "content": "喜欢简洁的中文回答。"}, "id": "remember-1", "type": "tool_call"}]),
        AIMessage(content="已记住你的回答偏好。"),
    ])
    ReactAgent(RagService(store), model, memory).answer("请记住我喜欢简洁的中文回答", [], [], session)
    assert memory.list_memories("semantic")[0]["content"] == "喜欢简洁的中文回答。"
    assert len(memory.list_memories("episodic")) == 1
    restored = MemoryStore(store.root)
    new_session = restored.create_session({})
    next_model = ScriptedModel(responses=[AIMessage(content="你喜欢简洁的中文回答。")])
    result = ReactAgent(RagService(store), next_model, restored).answer("我的回答偏好是什么？", [], [], new_session)
    assert "喜欢简洁的中文回答" in next_model.calls[0][0].content
    assert any(item["kind"] == "semantic" for item in result["memory_references"])


def test_agent_retrieves_episodes_and_updates_working_state(store):
    memory = MemoryStore(store.root)
    old_session = memory.create_session({})
    memory.record_turn(old_session, "论文阅读", "整理了实验设置。", [], [], {}, ["read_document"])
    session = memory.create_session({})
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "search_memories", "args": {"query": "上次论文阅读", "kind": "episodic"}, "id": "recall-1", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "update_working_memory", "args": {"task": "继续论文阅读", "constraints": ["先核对实验设置"]}, "id": "working-1", "type": "tool_call"}]),
        AIMessage(content="上次整理了实验设置。[M1]"),
    ])
    result = ReactAgent(RagService(store), model, memory).answer("上次论文读到哪里？", [], [], session)
    assert result["memory_references"][0]["kind"] == "episodic"
    assert memory.working(session)["task"] == "继续论文阅读"
    assert memory.working(session)["constraints"] == ["先核对实验设置"]
    assert memory.history(session)[-1]["content"] == "上次整理了实验设置。[M1]"


def test_memory_citation_validation_does_not_record_failed_episode(store):
    memory = MemoryStore(store.root)
    session = memory.create_session({})
    model = ScriptedModel(responses=[AIMessage(content="你之前读过这篇论文。[M99]")])
    result = ReactAgent(RagService(store), model, memory).answer("我之前读了什么？", [], [], session)
    assert "无法核对" in result["content"]
    assert not memory.list_memories("episodic")


def test_agent_rejects_stale_session_and_bounds_working_history(store):
    import pytest

    memory = MemoryStore(store.root)
    record = store.ingest("plan.txt", b"old plan")
    stale = memory.create_session({record["document_id"]: record["version"]})
    store.ingest("plan.txt", b"new plan")
    with pytest.raises(ValueError, match="版本"):
        ReactAgent(RagService(store), memory_store=memory).answer("期限？", [], [record["document_id"]], stale)
    session = memory.create_session({})
    for index in range(8):
        memory.record_turn(session, f"question {index}", f"answer {index}", [], [], {"task": "论文对比", "constraints": ["仅依据原文"], "notes": ""}, [], make_episode=False)
    model = ScriptedModel(responses=[AIMessage(content="继续。")])
    ReactAgent(RagService(store), model, memory).answer("继续任务", [], [], session)
    assert len(model.calls[0]) == 18  # 短对话在预算内，保留八轮完整原文。
    assert "仅依据原文" in model.calls[0][0].content
    assert any(message.content == "question 0" for message in model.calls[0])


def test_agent_reads_original_history_and_persists_history_citations(store):
    memory = MemoryStore(store.root)
    session = memory.create_session({})
    memory.record_turn(session, "预算为什么调整？", "因为报价变化，预算改为2800元。", [], [], {}, [], make_episode=False)
    turn_id = memory.turns(session)[0]["id"]
    model = ScriptedModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "search_history", "args": {"query": "预算调整"}, "id": "history-search", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "read_history", "args": {"turn_id": turn_id}, "id": "history-read", "type": "tool_call"}]),
        AIMessage(content="当时的答复说，预算因报价变化改为2800元。[H1]"),
    ])
    result = ReactAgent(RagService(store), model, memory).answer("当时为什么调整预算？", [], [], session)
    assert "2800元" in result["history_references"][0]["text"]
    assert result["history_references"][0]["turn_id"] == turn_id
    assert memory.history(session)[-1]["history_references"][0]["ref"] == "H1"
    bad = ScriptedModel(responses=[AIMessage(content="历史结论。[H99]")])
    rejected = ReactAgent(RagService(store), bad, memory).answer("还有什么？", [], [], session)
    assert "无法核对" in rejected["content"]
