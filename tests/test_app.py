from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_empty_app_starts_without_api_key(tmp_path, monkeypatch):
    from rag.vector_store import VectorStore
    import rag.vector_store

    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setattr(rag.vector_store, "VectorStore", lambda: VectorStore(root=tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "📚 私人文档助手"
    assert not app.chat_input[0].disabled


def test_scope_change_and_delete_clear_conversation(store, monkeypatch):
    import rag.vector_store
    from memory.store import MemoryStore

    record = store.ingest("example.md", b"Example document.")
    memory = MemoryStore(store.root)
    session = memory.create_session({record["document_id"]: record["version"]})
    memory.record_turn(session, "查阅文档", "历史结果", [], [], {}, [])
    monkeypatch.setattr(rag.vector_store, "VectorStore", lambda: store)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
    assert not app.exception
    assert not app.chat_input[0].disabled
    app.session_state["messages"] = [{"role": "user", "content": "old question"}]
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert app.session_state["messages"] == []
    assert not app.chat_input[0].disabled
    delete_button = next(button for button in app.button if button.label == "删除所选文档")
    delete_button.click().run()
    assert not app.exception
    assert store.list_documents() == []
    assert not memory.list_memories("episodic")
    with memory.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0


def test_memory_ui_save_edit_delete_and_restore_session(store, monkeypatch):
    import rag.vector_store
    from memory.store import MemoryStore

    monkeypatch.setattr(rag.vector_store, "VectorStore", lambda: store)
    memory = MemoryStore(store.root)
    saved = memory.create_session({})
    memory.record_turn(saved, "旧问题", "旧答复", [], [], {"task": "阅读论文", "constraints": ["中文"], "notes": ""}, [], make_episode=False)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
    picker = next(item for item in app.selectbox if item.label == "恢复对话")
    picker.set_value(saved).run()
    assert not app.exception
    assert app.session_state["messages"][-1]["content"] == "旧答复"
    assert next(item for item in app.text_area if item.label == "当前任务").value == "阅读论文"
    next(item for item in app.text_input if item.label == "记忆标题").set_value("回答偏好")
    next(item for item in app.text_area if item.label == "记忆内容").set_value("喜欢简洁回答。")
    next(item for item in app.button if item.label == "添加长期记忆").click().run()
    assert not app.exception
    assert memory.list_memories("semantic")[0]["content"] == "喜欢简洁回答。"
    next(item for item in app.text_area if item.label == "编辑内容").set_value("喜欢详细回答。")
    next(item for item in app.button if item.label == "保存修改").click().run()
    assert not app.exception
    assert memory.list_memories("semantic")[0]["content"] == "喜欢详细回答。"
    next(item for item in app.checkbox if item.label == "自动记录情景记忆").uncheck().run()
    assert not memory.record_episodes()
    next(item for item in app.button if item.label == "开启新对话").click().run()
    assert not app.exception
    assert app.session_state["session_id"] != saved
    assert not app.session_state["messages"]
    next(item for item in app.button if item.label == "删除这条记忆").click().run()
    assert not app.exception
    assert not memory.list_memories("semantic")


def test_structured_summary_and_history_sources_are_visible(store, monkeypatch):
    import rag.vector_store
    from memory.history import HistoryReferences
    from memory.store import MemoryStore

    monkeypatch.setattr(rag.vector_store, "VectorStore", lambda: store)
    memory = MemoryStore(store.root)
    session = memory.create_session({})
    memory.record_turn(session, "预算更新", "预算改为2800元。", [], [], {}, [], make_episode=False)
    turn = memory.turns(session)[0]
    page = HistoryReferences().page(turn, 0)
    memory.record_turn(session, "为什么？", "历史答复如此。[H1]", [], [], {}, [], make_episode=False, history_references=[page])
    memory.save_summary_view(session, {"items": [{"category": "correction", "text": "预算更新。", "evidence": [{"turn_id": turn["id"], "role": "assistant", "quote": "预算改为2800元。"}]}], "warning": "部分历史尚未完成摘要。", "items_not_in_context": 1})
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
    next(item for item in app.selectbox if item.label == "恢复对话").set_value(session).run()
    assert not app.exception
    assert any("部分历史尚未完成摘要" in item.value for item in app.warning)
    assert any(item.label == "查看本轮回查的历史原文" for item in app.expander)
