from abc import ABC, abstractmethod
from typing import Optional

from langchain_community.chat_models import ChatTongyi
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings
from utils.config_handler import rag_config

class BaseMadelFactory(ABC):
    @abstractmethod
    def generate(self)->Optional[Embeddings|BaseChatModel]:
        pass

class ChatModelFactory(BaseMadelFactory):
    def generate(self)->Optional[BaseChatModel]:
        return ChatTongyi(model=rag_config["chat_model_name"])

class EmbeddingsFactory(BaseMadelFactory):
    def generate(self)->Optional[Embeddings]:
        return DashScopeEmbeddings(model=rag_config["embedding_model_name"])


chat_model=ChatModelFactory().generate()
embed_model=EmbeddingsFactory().generate()