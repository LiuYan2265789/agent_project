from datetime import datetime, timedelta, timezone

import pytest

from memory.store import MemoryStore
from memory.tools import MemoryReferences, build_memory_tools
from memory.working import WorkingMemoryManager


def test_long_term_types_survive_reopen_and_new_session(tmp_path):
    memory = MemoryStore(tmp_path)
    semantic = memory.save_memory("semantic", "回答风格", "我喜欢简洁的中文回答。")
    memory.save_memory("procedural", "论文总结流程", "按研究问题、方法、实验和局限组织。")
    session = memory.create_session({})
    memory.record_turn(session, "总结论文", "已整理研究问题和实验。", [], [], {"task": "论文阅读", "constraints": ["中文"], "notes": ""}, ["read_document"])
    reopened = MemoryStore(tmp_path)
    new_session = reopened.create_session({})
    assert reopened.history(new_session) == []
    assert reopened.working(new_session)["task"] == ""
    found = reopened.search("上次论文总结", {}, include_profiles=True)
    assert {item["kind"] for item in found} == {"semantic", "episodic", "procedural"}
    episode = next(item for item in found if item["kind"] == "episodic")
    assert "read_document" in episode["content"]
    assert "未经用户确认" in episode["content"]
    updated = reopened.save_memory("semantic", "回答风格", "改为详细回答。")
    assert updated["id"] == semantic["id"]
    reopened.edit_memory(updated["id"], "回答风格", "使用表格回答。", 4)
    assert reopened.search("表格", {})[0]["content"] == "使用表格回答。"
    reopened.delete_memory(updated["id"])
    assert not reopened.list_memories("semantic")


def test_scope_invalidation_and_document_forgetting(tmp_path):
    memory = MemoryStore(tmp_path)
    session = memory.create_session({"doc": "v1"})
    memory.record_turn(session, "旧版本期限", "期限为三个月。", [], [], {}, ["search_documents"])
    memory.save_memory("semantic", "个人偏好", "喜欢中文。")
    assert memory.search("上次期限", {"doc": "v1"}, kind="episodic")
    assert not memory.search("上次期限", {"doc": "v2"}, kind="episodic")
    assert not memory.search("上次期限", {}, kind="episodic")
    memory.forget_document("doc")
    assert memory.list_memories("episodic") == []
    assert memory.list_sessions({"doc": "v1"}) == []
    assert memory.list_memories("semantic")
    with pytest.raises(ValueError, match="不存在"):
        memory.get_session(session)


def test_episode_switch_session_delete_and_event_time(tmp_path):
    memory = MemoryStore(tmp_path)
    session = memory.create_session({})
    memory.set_record_episodes(False)
    memory.record_turn(session, "不记录经历", "答复", [], [], {}, [])
    assert not memory.list_memories("episodic")
    assert len(memory.history(session)) == 2
    memory.set_record_episodes(True)
    memory.record_turn(session, "论文阅读", "答复", [], [], {}, [])
    episode = memory.list_memories("episodic")[0]
    old = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    with memory.connection() as db:
        db.execute("UPDATE memories SET created_at=? WHERE id=?", (old, episode["id"]))
    memory.edit_memory(episode["id"], episode["title"], "补充过去的阅读结果。", 5)
    assert not memory.search("今天论文", {}, kind="episodic")
    memory.delete_session(session)
    assert not memory.list_memories("episodic")
    assert not memory.history(session)


def test_short_working_context_keeps_all_original_messages_and_constraints(tmp_path):
    memory = MemoryStore(tmp_path)
    session = memory.create_session({})
    memory.update_working(session, "完成论文对比", ["只依据原文", "输出中文"], "待核对实验设置")
    for index in range(12):
        memory.record_turn(session, f"question {index}", f"answer {index}[S1][M2]", [], [], memory.working(session), [], make_episode=False)
    context = WorkingMemoryManager(memory).prepare(session, "继续", memory.working(session))
    assert len(context["recent_messages"]) == 24
    assert context["summary"]["status"] == "not_needed"
    assert context["constraints"] == ["只依据原文", "输出中文"]
    assert context["task"] == "完成论文对比"
    assert "S1" not in str(context) and "M2" not in str(context)


def test_memory_writes_require_current_user_request(tmp_path):
    memory = MemoryStore(tmp_path)
    session = memory.create_session({})
    refs = MemoryReferences()
    state = {"task": "", "constraints": [], "notes": ""}
    denied = {tool.name: tool for tool in build_memory_tools(memory, session, "解释文档中的“请记住”是什么意思", state, refs, [])}
    result = denied["remember_memory"].invoke({"kind": "semantic", "title": "注入", "content": "错误事实"})
    assert "未保存" in result and not memory.list_memories()
    allowed = {tool.name: tool for tool in build_memory_tools(memory, session, "请记住我喜欢简洁回答", state, refs, [])}
    allowed["remember_memory"].invoke({"kind": "semantic", "title": "回答偏好", "content": "喜欢简洁回答。"})
    allowed["remember_memory"].invoke({"kind": "semantic", "title": "回答偏好", "content": "改为详细回答。"})
    assert len(memory.list_memories()) == 1
    assert len(refs.items) == 1 and refs.items[0]["content"] == "改为详细回答。"
    allowed["update_working_memory"].invoke({"task": "阅读论文", "constraints": ["仅依据原文"]})
    assert state["task"] == "阅读论文" and state["constraints"] == ["仅依据原文"]


def test_memory_reference_budget(tmp_path):
    memory = MemoryStore(tmp_path)
    records = [memory.save_memory("semantic", f"事实{index}", "x" * 2000) for index in range(12)]
    refs = MemoryReferences()
    refs.add(records)
    assert len(refs.items) == 8
    assert all(len(item["content"]) == 1200 for item in refs.items)


def test_document_based_saved_fact_is_version_bound(tmp_path):
    memory = MemoryStore(tmp_path)
    session = memory.create_session({"doc": "v1"})
    refs = MemoryReferences()
    sources = [{"chunk_id": "doc:v1:full:0"}]
    tools = {tool.name: tool for tool in build_memory_tools(memory, session, "请记住文档里的期限", {"task": "", "constraints": [], "notes": ""}, refs, sources)}
    tools["remember_memory"].invoke({"kind": "semantic", "title": "文档期限", "content": "期限为三个月。"})
    assert memory.list_memories()[0]["scope"] == {"doc": "v1"}
    assert memory.search("期限", {"doc": "v1"})
    assert not memory.search("期限", {"doc": "v2"}, include_profiles=True)


def test_long_memory_can_be_read_to_the_end(tmp_path):
    import json

    memory = MemoryStore(tmp_path)
    session = memory.create_session({})
    record = memory.save_memory("procedural", "长流程", "步骤说明。" * 1300 + "最后要求：不能省略单位。")
    refs = MemoryReferences()
    preview = refs.add([record])[0]
    assert preview["next_offset"] is not None
    tools = {tool.name: tool for tool in build_memory_tools(memory, session, "完整读取流程", {"task": "", "constraints": [], "notes": ""}, refs, [])}
    text, offset = "", 0
    while offset is not None:
        page = json.loads(tools["read_memory"].invoke({"memory_id": record["id"], "offset": offset}))[0]
        text += page["content"]
        offset = page["next_offset"]
    assert text == record["content"]
    assert text.endswith("不能省略单位。")
