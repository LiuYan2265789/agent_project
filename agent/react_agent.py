import re

from langchain.agents import create_agent
from langchain_core.messages import AIMessage

from agent.middleware import log_before_model, monitor_tool
from agent.tools import build_document_tools
from memory.tools import MemoryReferences, build_memory_tools
from memory.history import HistoryReferences, build_history_tools
from memory.working import WorkingMemoryManager, format_memory_context
from model.factory import get_chat_model
from rag.rag_service import RagService
from utils.prompt_loader import loader_system_prompt


class ReactAgent:
    def __init__(self, service=None, model=None, memory_store=None, summarizer=None):
        self.service = service or RagService()
        self.model = model
        self.memory_store = memory_store
        self.summarizer = summarizer

    def answer(self, query, history, document_ids, session_id=None):
        if len(query) > 20000:
            raise ValueError("单次问题不能超过 20000 字符，请缩短后重试。")
        if not document_ids and self.memory_store is None:
            return {"content": "请先上传并选择至少一份文档。", "sources": []}
        sources = []
        tools = build_document_tools(self.service, document_ids, sources)
        prompt = loader_system_prompt()
        references = MemoryReferences()
        history_references = HistoryReferences()
        if self.memory_store is not None:
            if session_id is None:
                raise ValueError("启用记忆时需要指定会话。")
            session = self.memory_store.get_session(session_id)
            if set(session["scope"]) != set(document_ids):
                raise ValueError("会话与当前文档范围不一致，请开启新对话。")
            current = {item["document_id"]: item["version"] for item in self.service.vector_store.list_documents()}
            if any(current.get(key) != value for key, value in session["scope"].items()):
                raise ValueError("会话关联的文档版本已经变化，请开启新对话。")
            state = self.memory_store.working(session_id)
            if not state["task"]:
                state["task"] = query[:2000]
            working = WorkingMemoryManager(self.memory_store, self.summarizer).prepare(session_id, query, state)
            recalled = references.add(self.memory_store.search(query, session["scope"], include_profiles=True))
            prompt += format_memory_context(working, recalled)
            history = working["recent_messages"]
            tools += build_memory_tools(self.memory_store, session_id, query, state, references, sources)
            tools += build_history_tools(self.memory_store, session_id, history_references)
        agent = create_agent(
            model=self.model or get_chat_model(),
            system_prompt=prompt,
            tools=tools,
            middleware=[monitor_tool, log_before_model],
        )
        # 只传当前浏览器会话历史；旧引用编号不能冒充本轮证据。
        messages = [
            {"role": item["role"], "content": re.sub(r"\[(?:S|M|H)\d+\]", "", item["content"])}
            for item in history
        ]
        messages.append({"role": "user", "content": query})
        result = agent.invoke({"messages": messages}, config={"recursion_limit": 16})
        final = result["messages"][-1]
        if not isinstance(final, AIMessage) or final.tool_calls:
            raise RuntimeError("Agent 未生成最终答复，请重试。")
        text = final.text
        if not text.strip():
            raise RuntimeError("模型返回空答复，请重试。")
        valid_refs = {item["ref"] for item in sources}
        invalid_refs = set(re.findall(r"\[(S\d+)\]", text)) - valid_refs
        invalid_refs |= set(re.findall(r"\[(M\d+)\]", text)) - {item["ref"] for item in references.items}
        invalid_refs |= set(re.findall(r"\[(H\d+)\]", text)) - {item["ref"] for item in history_references.items}
        if invalid_refs:
            # 编号存在性校验并不能证明结论被证据支持。
            text = "本次回答包含无法核对的引用，请重新提问或缩小文档范围。"
        response = {"content": text, "sources": sources}
        if self.memory_store is not None:
            used_tools = [call["name"] for message in result["messages"] if isinstance(message, AIMessage) for call in message.tool_calls]
            self.memory_store.record_turn(session_id, query, text, sources, references.items, state, used_tools, make_episode=not invalid_refs, history_references=history_references.items)
            response["memory_references"] = references.items
            response["history_references"] = history_references.items
            response["memory_status"] = working["summary"]
        return response
