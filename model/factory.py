import os
from functools import lru_cache

from utils.config_handler import rag_config


def require_api_key():
    if not os.environ.get("DASHSCOPE_API_KEY"):
        raise ValueError("请先设置 DASHSCOPE_API_KEY 环境变量，再导入文档或提问。")


@lru_cache(maxsize=1)
def get_chat_model():
    require_api_key()
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=rag_config["chat_model_name"],
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url=rag_config["chat_base_url"],
        temperature=0,
        timeout=60,
        max_retries=1,
        use_responses_api=False,
        extra_body={"enable_thinking": False},
    )


@lru_cache(maxsize=1)
def get_embedding_model():
    require_api_key()
    from langchain_community.embeddings import DashScopeEmbeddings

    return DashScopeEmbeddings(model=rag_config["embedding_model_name"])
