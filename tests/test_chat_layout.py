from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_new_messages_and_errors_stay_above_chat_input(store, monkeypatch):
    import agent.react_agent
    import rag.vector_store

    class FakeAgent:
        def __init__(self, service, memory_store):
            self.memory = memory_store

        def answer(self, query, history, selected, session_id):
            if query == "模拟失败":
                raise RuntimeError("测试错误")
            content = f"回答：{query}"
            self.memory.record_turn(session_id, query, content, [], [], {}, [], make_episode=False)
            return {"content": content, "sources": []}

    monkeypatch.setattr(rag.vector_store, "VectorStore", lambda: store)
    monkeypatch.setattr(agent.react_agent, "ReactAgent", FakeAgent)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
    for query, count in (("第一问", 2), ("第二问", 4), ("模拟失败", 6)):
        app.chat_input[0].set_value(query).run()
        assert not app.exception
        children = list(app.tabs[0].children.values())
        assert children[0].type == "flex_container"
        assert children[1].type == "chat_input"
        assert len(children[0].get("chat_message")) == count
        assert len(app.chat_message) == count
        assert all(child.type != "chat_message" for child in children[2:])
    assert app.error[0].value == "本次回答未完成：测试错误"
