import pytest

from model.factory import get_chat_model, get_embedding_model


def test_missing_key_has_clear_error(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    get_chat_model.cache_clear()
    get_embedding_model.cache_clear()
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        get_chat_model()
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        get_embedding_model()


def test_provider_objects_and_tool_binding_without_network(monkeypatch):
    from langchain_core.tools import tool

    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-construction-test")
    get_chat_model.cache_clear()
    get_embedding_model.cache_clear()
    try:
        @tool
        def example(query: str) -> str:
            """Example tool for binding validation, never sent to the provider."""
            return query
        model = get_chat_model()
        assert model.bind_tools([example]) is not None
        assert str(model.openai_api_base) == "https://dashscope.aliyuncs.com/compatible-mode/v1"
        assert model.extra_body == {"enable_thinking": False}
        assert get_embedding_model().model == "text-embedding-v4"
    finally:
        get_chat_model.cache_clear()
        get_embedding_model.cache_clear()
