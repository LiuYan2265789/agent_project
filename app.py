from datetime import datetime
import json

import streamlit as st

from agent.react_agent import ReactAgent
from memory.store import CHINA_TZ, KINDS, MemoryStore
from rag.rag_service import RagService
from rag.vector_store import VectorStore


st.set_page_config(page_title="私人文档助手", page_icon="📚", layout="wide")
st.title("📚 私人文档助手")
st.caption("基于原文问答，管理当前任务，并召回过去的工作经历与个人偏好。")

if "document_store" not in st.session_state:
    st.session_state.document_store = VectorStore()
store = st.session_state.document_store
if "memory_store" not in st.session_state:
    st.session_state.memory_store = MemoryStore(root=store.root)
memories = st.session_state.memory_store


def new_conversation(scope):
    session_id = memories.create_session(scope)
    st.session_state.session_id = session_id
    st.session_state.session_picker = session_id
    st.session_state.messages = []


with st.sidebar:
    st.header("我的文档")
    st.caption("支持 PDF、TXT、Markdown，单文件最大 20 MB。扫描件需先进行 OCR。")
    files = st.file_uploader("选择文档", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("导入文档", disabled=not files):
        for uploaded in files:
            try:
                with st.spinner(f"正在导入 {uploaded.name}…"):
                    record = store.ingest(uploaded.name, uploaded.getvalue())
                action = {"added": "已导入", "updated": "已更新", "unchanged": "内容未变，已跳过"}[record["status"]]
                st.success(f"{uploaded.name}：{action}（{record['chunks']} 个片段）")
            except Exception as exc:
                st.error(f"导入失败：{exc}")

    records = store.list_documents()
    names = {item["document_id"]: item["name"] for item in records}
    selected = st.multiselect("问答范围", options=list(names), default=list(names), format_func=names.get)
    scope = {item["document_id"]: item["version"] for item in records if item["document_id"] in selected}
    if records:
        to_delete = st.selectbox("删除文档", options=list(names), format_func=names.get)
        st.caption("删除文档时，同时删除关联对话和记忆中的历史副本。")
        if st.button("删除所选文档", type="secondary"):
            try:
                memories.forget_document(to_delete)
                store.delete_document(to_delete)
                st.rerun()
            except Exception as exc:
                st.error(f"删除失败：{exc}")

    st.divider()
    st.subheader("会话与工作记忆")
    sessions = memories.list_sessions(scope)
    session_names = {item["id"]: item["title"] for item in sessions}
    if st.session_state.get("session_id") not in session_names:
        new_conversation(scope)
        sessions = memories.list_sessions(scope)
        session_names = {item["id"]: item["title"] for item in sessions}
    if st.session_state.get("session_picker") not in session_names:
        st.session_state.session_picker = st.session_state.session_id
    session_id = st.selectbox("恢复对话", options=list(session_names), format_func=session_names.get, key="session_picker")
    st.session_state.session_id = session_id
    st.session_state.messages = memories.history(session_id)
    st.caption("这里列出当前文档范围的对话；改变范围会开启或恢复对应范围的会话。")
    st.button("开启新对话", on_click=new_conversation, args=(scope,))
    if st.button("删除当前对话及其情景记忆"):
        memories.delete_session(session_id)
        st.session_state.pop("session_id", None)
        st.rerun()

    work = memories.working(session_id)
    with st.expander("查看与编辑工作记忆"):
        with st.form(f"working_{session_id}_{work['revision']}"):
            task = st.text_area("当前任务", value=work["task"], max_chars=2000)
            constraints = st.text_area("任务约束（每行一条）", value="\n".join(work["constraints"]))
            notes = st.text_area("工作笔记", value=work["notes"], max_chars=2000)
            if st.form_submit_button("保存工作记忆"):
                try:
                    memories.update_working(session_id, task, constraints.splitlines(), notes)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        st.caption("较早对话的结构化摘要与原文出处")
        if work["summary"]:
            try:
                summary = json.loads(work["summary"])
            except json.JSONDecodeError:
                st.info("旧摘录已停用，下次问答将按新策略整理原始对话。")
            else:
                if summary.get("warning"):
                    st.warning(summary["warning"])
                labels = {"task": "任务", "constraint": "约束", "fact": "历史陈述", "decision": "决定", "correction": "更正", "open_question": "待确认", "next_action": "下一步"}
                for item in summary.get("items", []):
                    st.write(f"{labels[item['category']]}：{item['text']}")
                    for evidence in item["evidence"]:
                        role = "用户原话" if evidence["role"] == "user" else "历史助手答复"
                        st.caption(f"历史记录 {evidence['turn_id']} · {role}")
                        st.text(evidence["quote"])
                if summary.get("items_not_in_context"):
                    st.caption("还有较早记录未放入本次上下文，可要求助手回查历史原文。")
                if not summary.get("items"):
                    st.caption("暂无摘要条目，短对话直接使用原文。")
        else:
            st.caption("达到长对话阈值后自动生成摘要；短对话直接使用原文。")
    recording = st.checkbox("自动记录情景记忆", value=memories.record_episodes())
    if recording != memories.record_episodes():
        memories.set_record_episodes(recording)
    st.caption("记录生成的答复及处理过程，不代表任务结果已验证；可在“长期记忆”页查看或删除。")
    st.divider()
    st.caption("文档、会话与记忆保存在本机。默认云端模型会接收相关原文、对话和召回记忆；长对话整理时会分批发送待摘要历史。仅供个人本地使用。")


def display_sources(sources):
    if sources:
        with st.expander("查看本轮获取的参考原文"):
            st.caption("引用编号已做存在性检查，结论是否被充分支持仍需核对原文。")
            for source in sources:
                page = f"，第 {source['page']} 页" if source["page"] else ""
                st.text(f"[{source['ref']}] {source['source']}{page}")
                st.text(source["text"])


def display_memories(references):
    if references:
        with st.expander("查看本轮使用的历史记忆"):
            st.caption("记忆是历史记录或用户提供的信息，不代替当前文档证据。")
            for item in references:
                st.text(f"[{item['ref']}] {KINDS[item['kind']]}：{item['title']}")
                st.text(item["content"])
                if item.get("next_offset") is not None:
                    st.caption("此处为部分内容，可要求助手读取这条记忆的后续原文。")


def display_history(references):
    if references:
        with st.expander("查看本轮回查的历史原文"):
            for item in references:
                st.text(f"[{item['ref']}] 历史记录 {item['turn_id']}，字符 {item['offset']}–{item['offset'] + len(item['text'])}/{item['total_chars']}")
                st.text(item["text"])
                if item["next_offset"] is not None:
                    st.caption("这条记录尚有后续内容，可以继续请求读取。")


chat_tab, memory_tab = st.tabs(["文档对话", "长期记忆"])
with chat_tab:
    messages_container = st.container(key="chat_messages")
    with messages_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                display_sources(message.get("sources", []))
                display_memories(message.get("memory_references", []))
                display_history(message.get("history_references", []))
        if not records:
            st.info("上传文档后可以查阅原文；也可以先保存个人偏好，或询问过去的任务。示例文档位于 data/examples/项目说明.md。")
    query = st.chat_input("询问文档、继续任务，或输入“请记住……”")
    if query:
        with messages_container:
            with st.chat_message("user"):
                st.write(query)
            try:
                with st.chat_message("assistant"):
                    with st.spinner("正在查阅文档与记忆…"):
                        result = ReactAgent(service=RagService(store), memory_store=memories).answer(query, [], selected, session_id=session_id)
                    st.write(result["content"])
                    display_sources(result["sources"])
                    display_memories(result.get("memory_references", []))
                    display_history(result.get("history_references", []))
                    status = result.get("memory_status", {})
                    if status.get("warning"):
                        st.warning(status["warning"])
                st.session_state.messages = memories.history(session_id)
            except Exception as exc:
                st.error(f"本次回答未完成：{exc}")

with memory_tab:
    st.subheader("长期记忆管理")
    st.caption("语义记忆保存背景与偏好；情景记忆记录过去做过什么；程序性记忆保存你指定的处理流程。")
    with st.expander("手动添加记忆"):
        with st.form("add_memory", clear_on_submit=True):
            kind = st.selectbox("记忆类型", options=list(KINDS), format_func=KINDS.get)
            title = st.text_input("记忆标题", max_chars=120)
            content = st.text_area("记忆内容", max_chars=10000)
            importance = st.number_input("重要程度", min_value=1, max_value=5, value=3)
            st.caption("同类型的语义或程序性记忆使用相同标题时会更新已有条目。手动背景与规则默认跨文档使用。")
            if st.form_submit_button("添加长期记忆"):
                try:
                    memories.save_memory(kind, title, content, int(importance), scope=scope if kind == "episodic" else {})
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    kind_filter = st.selectbox("筛选类型", options=["all", *KINDS], format_func=lambda value: "全部" if value == "all" else KINDS[value])
    search = st.text_input("搜索标题或内容")
    items = memories.list_memories(None if kind_filter == "all" else kind_filter)
    if search:
        items = [item for item in items if search.lower() in (item["title"] + item["content"]).lower()]
    if not items:
        st.info("暂无匹配记忆。")
    else:
        labels = {item["id"]: f"{KINDS[item['kind']]} · {item['title']} · {item['id'][:6]}" for item in items}
        chosen = st.selectbox("选择记忆", options=list(labels), format_func=labels.get)
        item = next(item for item in items if item["id"] == chosen)
        timestamp = datetime.fromisoformat(item["created_at"]).astimezone(CHINA_TZ).strftime("%Y-%m-%d %H:%M")
        st.caption(f"创建时间：{timestamp}（北京时间）；来源：{item['origin']}")
        current_versions = {record["document_id"]: record["version"] for record in records}
        if any(current_versions.get(key) != value for key, value in item["scope"].items()):
            st.info("关联文档已经更新，这条历史记录不会作为当前版本的记忆召回。")
        with st.form(f"edit_memory_{chosen}_{item['updated_at']}"):
            edited_title = st.text_input("编辑标题", value=item["title"], max_chars=120)
            edited_content = st.text_area("编辑内容", value=item["content"], max_chars=10000)
            edited_importance = st.number_input("编辑重要程度", min_value=1, max_value=5, value=item["importance"])
            if st.form_submit_button("保存修改"):
                try:
                    memories.edit_memory(chosen, edited_title, edited_content, int(edited_importance))
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        st.caption("删除长期记忆不会删除来源对话中的原话；如需同时清理，请删除对应对话。")
        if st.button("删除这条记忆"):
            memories.delete_memory(chosen)
            st.rerun()
