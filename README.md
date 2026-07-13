# 扫地机器人智能客服 Agent

一个面向扫地机器人与扫拖一体机器人的智能客服项目。项目基于 LangChain / LangGraph 构建 ReAct Agent，接入通义千问模型，并结合本地 RAG 知识库、实时天气、用户位置和模拟使用记录，为用户提供产品问答、故障排查、维护建议及个性化使用报告。

## 核心能力

- **专业知识问答**：从本地扫地机器人资料中检索内容，再由模型归纳回答。
- **故障与维护建议**：覆盖常见故障、选购、维护保养和使用技巧等场景。
- **天气与环境判断**：查询用户所在城市及实时天气，辅助判断设备使用环境。
- **个性化使用报告**：读取用户清洁效率、耗材状态和同类对比数据，动态切换报告提示词并生成 Markdown 报告。
- **流式对话界面**：通过 Streamlit 提供聊天式 Web 页面和逐字输出效果。
- **工具调用监控**：中间件记录模型与工具的调用过程，日志写入 `logs/`。
- **知识库增量导入**：支持 PDF、TXT 文档，并使用 MD5 记录避免重复导入同一文件。

## 工作流程
```mermaid
flowchart LR
    U[用户] --> UI[Streamlit 聊天界面]
    UI --> A[ReAct Agent]
    A <--> LLM[通义千问]
    A --> RAG[RAG 检索工具]
    RAG --> DB[(Chroma 向量库)]
    DB --> DOC[PDF / TXT 知识文档]
    A --> ENV[天气与位置工具]
    A --> REPORT[用户报告工具]
    REPORT --> CSV[CSV 使用记录]
    REPORT --> MW[动态提示词中间件]
```



普通问答会根据需要调用 RAG、天气或位置工具；当 Agent 判断用户需要个人使用报告时，会通过中间件写入报告上下文，将系统提示词切换为报告生成模板，再读取 CSV 中的用户使用记录。

## 技术栈

- Python 3.10+
- Streamlit
- LangChain / LangGraph
- 通义千问（`qwen3-max`）
- DashScope Embeddings（`text-embedding-v4`）
- Chroma
- PyYAML / PyPDF

## 项目结构

```text
agent_project/
├── app.py                       # Streamlit 应用入口
├── agent/
│   ├── react_agent.py           # Agent 创建与流式执行
│   ├── tools.py                 # RAG、天气、位置、报告等工具
│   └── middleware.py            # 工具监控、模型日志、动态提示词
├── rag/
│   ├── vector_store.py          # 文档切分、向量化、入库与检索
│   └── rag_service.py           # 检索增强生成服务
├── model/
│   └── factory.py               # 对话模型与嵌入模型工厂
├── config/
│   ├── agent.yml                # 用户与外部数据配置
│   ├── chroma.yml               # Chroma 和文档切分配置
│   ├── prompt.yml               # 提示词文件路径
│   └── rag.yml                  # 模型名称配置
├── prompt/
│   ├── main_prompt.txt          # 智能客服主提示词
│   ├── rag_summarize_prompt.txt # RAG 总结提示词
│   └── report_prompt.txt        # 使用报告提示词
├── data/
│   ├── external/records.csv     # 模拟用户使用记录
│   └── *.pdf / *.txt            # 扫地机器人知识文档
├── utils/                        # 配置、文件、路径、日志等工具
└── md5.text                      # 已导入知识文件的 MD5 记录
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/LiuYan2265789/agent_project.git
cd agent_project
```

### 2. 创建虚拟环境

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
source .venv/bin/activate
```

### 3. 安装依赖

项目当前尚未提供锁定版本的依赖文件，可先安装代码实际使用的依赖：

```bash
pip install streamlit langchain langchain-community langchain-chroma langchain-text-splitters langgraph pyyaml pypdf dashscope
```

### 4. 配置 DashScope API Key

本项目通过 DashScope 调用通义千问对话模型和嵌入模型。请先在阿里云百炼控制台获取 API Key，然后设置环境变量。

Windows PowerShell：

```powershell
$env:DASHSCOPE_API_KEY="你的 API Key"
```

macOS / Linux：

```bash
export DASHSCOPE_API_KEY="你的 API Key"
```

请勿将真实 API Key 写入代码或提交到 GitHub。

### 5. 初始化本地知识库

`chroma_db/` 不会提交到 GitHub。首次在新环境克隆项目时，需要先清空仓库中已有的历史导入记录，再重新生成本机向量库：

```bash
python -c "from pathlib import Path; Path('md5.text').write_text('', encoding='utf-8')"
python rag/vector_store.py
```

这一步会读取 `data/` 根目录中的 PDF、TXT 文件，切分文本并调用嵌入模型写入 `chroma_db/`。如果本机已经构建过可用知识库，不要重复清空 `md5.text`。

### 6. 启动应用

```bash
streamlit run app.py
```

启动后，浏览器通常会自动打开 `http://localhost:8501`。

## 使用示例

可以在聊天框中尝试：

- `扫地机器人无法自动回充，应该怎么排查？`
- `家里有宠物，主刷和滤网多久清理一次？`
- `我所在城市今天的湿度适合使用拖地功能吗？`
- `生成我的扫地机器人使用报告。`

## 配置说明

| 文件 | 主要配置 | 默认值或用途 |
| --- | --- | --- |
| `config/rag.yml` | `chat_model_name` | `qwen3-max` |
| `config/rag.yml` | `embedding_model_name` | `text-embedding-v4` |
| `config/chroma.yml` | `persist_directory` | 本地向量库目录 `chroma_db` |
| `config/chroma.yml` | `k` | 每次检索返回 3 个文本片段 |
| `config/chroma.yml` | `chunk_size` / `chunk_overlap` | 文档分块大小 200、重叠 20 |
| `config/agent.yml` | `external_data_path` | 模拟用户记录 CSV 路径 |
| `config/agent.yml` | `user_id` | 演示环境可随机取得的用户 ID |
| `config/prompt.yml` | 提示词路径 | 主问答、RAG 总结和报告提示词 |

修改配置文件后，重新启动应用即可使新配置生效。修改知识文档后，还需要重新运行 `python rag/vector_store.py` 完成增量导入。

## 添加或重建知识库

### 添加新资料

1. 将 UTF-8 编码的 `.txt` 文件或 `.pdf` 文件放入 `data/` 根目录。
2. 运行 `python rag/vector_store.py`。
3. 程序会计算文件 MD5；已经导入过且内容未变化的文件会自动跳过。

### 完全重建

需要清理旧分片或重新调整切分参数时，删除本地 `chroma_db/`，清空 `md5.text`，再运行知识库初始化命令。执行前请确认不再需要原有的本地向量数据。

## 数据与外部服务说明

- `data/external/records.csv` 是用于演示报告功能的模拟数据，不代表真实用户数据。
- `get_user_id` 当前会从 `config/agent.yml` 的示例 ID 中随机选择一个，属于演示实现。
- 用户城市通过 `ip-api.com` 获取，天气通过 `wttr.in` 获取；相关功能需要网络连接，第三方服务不可用时会返回降级提示。
- 对话和向量化均会调用 DashScope，因此运行和构建知识库可能产生相应的 API 用量。
- 运行日志保存在 `logs/`，本地向量数据保存在 `chroma_db/`；这两个目录都已被 Git 忽略。

## GitHub

项目地址：[LiuYan2265789/agent_project](https://github.com/LiuYan2265789/agent_project)
