# 白血病健康知识顾问 (leukemia-agent)

> 基于大语言模型的白血病知识科普助手，支持多界面交互、知识库检索、Function Calling、MCP 协议和 REST API。

---

## 目录

1. [项目概述](#1-项目概述)
2. [技术架构](#2-技术架构)
3. [文件结构](#3-文件结构)
4. [环境准备](#4-环境准备)
5. [配置说明](#5-配置说明)
6. [快速开始](#6-快速开始)
7. [各模块详解](#7-各模块详解)
   - [7.1 基础对话 —— basic_chat.py](#71-基础对话)
   - [7.2 RAG 问答 —— rag_agent.py](#72-rag-问答)
   - [7.3 Gradio Web UI —— app_gradio.py](#73-gradio-web-ui)
   - [7.4 AI Agent —— agent.py](#74-ai-agent)
   - [7.5 REST API —— api_service.py](#75-rest-api)
   - [7.6 MCP Server —— mcp_server.py](#76-mcp-server)
   - [7.7 知识库构建 —— build_knowledge.py](#77-知识库构建)
8. [智能体概念解析](#8-智能体概念解析)
9. [Docker 部署](#9-docker-部署)
10. [测试](#10-测试)
11. [常见问题](#11-常见问题)

---

## 1. 项目概述

本项目是一个**白血病健康知识顾问**，利用大语言模型（LLM）结合医学知识库，为用户提供白血病相关的科普信息。

**核心能力：**
- 白血病基础知识科普（类型、症状、诊断方法）
- 常见检查项目解读（血常规、骨穿、流式、基因检测等）
- 治疗方式介绍（化疗、靶向治疗、免疫治疗、移植等）
- 治疗期间副作用管理建议（感染预防、饮食营养、口腔护理等）
- 康复期随访和生活质量指导

**交互方式（支持 4 种）：**

| 方式 | 入口 | 适用场景 |
|------|------|---------|
| 命令行 | `basic_chat.py` | 快速测试、验证提示词 |
| 命令行 + 知识库 | `rag_agent.py` | 带检索的命令行问答 |
| Web 界面 | `app_gradio.py` | 主要交互方式，图形化管理 |
| HTTP API | `api_service.py` | 远程调用、系统集成 |

**智能体能力（额外 3 种高级交互）：**

| 方式 | 入口 | 适用场景 |
|------|------|---------|
| Function Calling | `agent.py` | 工具调用、计算、知识检索 |
| MCP 协议 | `mcp_server.py` | MCP 客户端集成 |
| REST API | `api_service.py` | 任意 HTTP 客户端集成 |

---

## 2. 技术架构

```
用户交互层
├── Gradio Web UI (app_gradio.py)    ← 图形界面
├── FastAPI REST API (api_service.py) ← HTTP 接口
└── 命令行 (basic_chat.py / rag_agent.py / agent.py)

核心逻辑层
├── Agent 引擎 (agent.py)            ← Function Calling
├── MCP Server (mcp_server.py)       ← MCP 协议
├── RAG 引擎 (rag_agent.py)          ← 检索增强生成
└── 向量化引擎 (embeddings.py)       ← TF-IDF / API

数据层
├── MySQL (db.py)                    ← 知识库 + 对话历史
└── 文件系统 (medical_docs/)         ← 原始文档

基础设施
├── Logger (logger.py)               ← 日志系统
├── Config (config.py)               ← 统一配置
├── Docker + docker-compose          ← 容器化部署
└── 测试 (tests/)                    ← 自动化测试
```

**关键依赖：**
- `openai` — 调用 LLM API（兼容 DeepSeek、通义千问等）
- `numpy` — 向量运算与相似度计算
- `scikit-learn` — TF-IDF 文本向量化
- `pymysql` — MySQL 数据库操作
- `gradio>=4.0,<6.0` — Web UI 框架（兼容 4.x 和 5.x）
- `fastapi` / `uvicorn` — REST API 服务
- `mcp` — MCP 协议支持
- `langgraph` — Agent 状态机构架（StateGraph）
- `langchain` — 文档加载与文本切片

---

## 3. 文件结构

```
D:\leukemia-agent\
│
├── config.py              # 统一配置文件（API Key、模型、数据库等）
├── basic_chat.py          # [阶段1] 基础对话（纯 LLM，无知识库）
├── rag_agent.py           # [阶段2] RAG 知识库问答（命令行）
├── web_agent.py           # [阶段3] 旧版 Gradio Web 界面
├── app_gradio.py          # [增强] 新版 Gradio Web UI（3个标签页）
├── agent.py               # [增强] AI Agent + Function Calling
├── api_service.py         # [增强] FastAPI REST API 服务
├── mcp_server.py          # [增强] MCP 协议服务
├── build_knowledge.py     # 知识库构建工具
│
├── embeddings.py          # 向量化引擎（TF-IDF / API 策略模式）
├── db.py                  # MySQL 数据库操作封装
├── logger.py              # 日志系统（控制台 + 文件）
├── init_db.sql            # MySQL 初始化 SQL 脚本
│
├── download_pdfs.py       # PDF 文档下载工具（可选）
├── requirements.txt       # Python 依赖列表
├── Dockerfile             # Docker 镜像构建
├── docker-compose.yml     # Docker Compose 编排
├── .gitignore             # Git 忽略规则
├── .env                   # 环境变量文件（可选，已 gitignore）
│
├── medical_docs\          # 医学文档目录（知识库原始文档）
│   ├── *.txt              # 文本格式文档
│   └── *.pdf              # PDF 格式文档
│
├── tests\                 # 自动化测试
│   ├── __init__.py
│   ├── test_embeddings.py # 向量化引擎测试
│   └── test_rag.py        # RAG 检索流程测试
│
├── venv\                  # 虚拟环境（本地生成，已 gitignore）
├── logs\                  # 日志输出目录（自动创建）
└── tfidf_vectorizer.pkl   # TF-IDF 向量化器缓存文件（自动生成）
```

---

## 4. 环境准备

### 4.1 安装 Python

需要 Python 3.10 或更高版本。推荐 Python 3.12+。项目在 Python 3.13 下验证通过。

### 4.2 创建虚拟环境（推荐）

```bash
cd D:\leukemia-agent
python -m venv venv
.\venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

每次运行前需要激活虚拟环境：
```bash
.\venv\Scripts\activate
```

### 4.3 启动 MySQL

需要本地运行 MySQL 服务（或使用 Docker 版 MySQL）。

**方式一：本地 MySQL**

1. 安装 MySQL 8.0+
2. 执行初始化脚本：

```bash
mysql -u root -p < init_db.sql
mysql -u root -p --database=leukemia_agent -e "$(Get-Content init_db.sql -Raw)"
```

3. 确认 `config.py` 中的 MySQL 配置正确

**方式二：Docker MySQL**

```bash
docker run -d \
  --name leukemia-mysql \
  -e MYSQL_ROOT_PASSWORD=root \
  -e MYSQL_DATABASE=leukemia_agent \
  -p 3306:3306 \
  mysql:8.0
```

### 4.4 获取 API Key

项目默认使用 DeepSeek API。需要先在 [DeepSeek 官网](https://platform.deepseek.com/) 注册并获取 API Key。

配置方式一（推荐）：填入 `config.py` 中
```python
DEEPSEEK_API_KEY = "sk-你的API Key"
```

配置方式二：通过环境变量（优先级更高）
```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY="sk-你的API Key"

# Linux/Mac
export DEEPSEEK_API_KEY="sk-你的API Key"
```

### 4.5 构建知识库

```bash
python build_knowledge.py
```

此命令会将 `medical_docs/` 目录下的文档处理后存入 MySQL。

---

## 5. 配置说明

所有配置集中在 `config.py` 中，主要配置项：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `API_PROVIDER` | `"deepseek"` | API 提供商，可选 `"deepseek"` 或 `"tongyi"` |
| `DEEPSEEK_API_KEY` | `sk-xxx` | DeepSeek API Key |
| `DEEPSEEK_MODEL` | `"deepseek-chat"` | 模型名称 |
| `TEMPERATURE` | `0.3` | 生成温度（0-1），越低越确定 |
| `MAX_TOKENS` | `2048` | 最大生成 Token 数 |
| `MYSQL_HOST` | `"localhost"` | MySQL 主机地址 |
| `MYSQL_PORT` | `3306` | MySQL 端口 |
| `MYSQL_USER` | `"root"` | 数据库用户名 |
| `MYSQL_PASSWORD` | `"root"` | 数据库密码 |
| `DOC_DIR` | `"./medical_docs"` | 文档目录 |
| `CHUNK_SIZE` | `500` | 文本切片大小（字符数） |
| `CHUNK_OVERLAP` | `100` | 切片重叠字符数 |
| `TOP_K` | `3` | 检索返回的片段数量 |
| `API_HOST` | `"0.0.0.0"` | API 服务监听地址 |
| `API_PORT` | `8000` | API 服务端口 |
| `LOG_LEVEL` | `"INFO"` | 日志级别（DEBUG/INFO/WARNING/ERROR） |
| `LOG_DIR` | `"./logs"` | 日志文件目录 |
| `GRADIO_HOST` | `"localhost"` | Gradio 监听地址 |
| `GRADIO_PORT` | `7860` | Gradio 端口 |

**更换模型：**

在 `config.py` 的 `SUPPORTED_MODELS` 字典中添加模型配置，然后在 Gradio UI 的"配置"标签页中切换。

---

## 6. 快速开始

### 场景一：试试基础对话（无需知识库）

```bash
python basic_chat.py
```

纯 LLM 对话，不依赖 MySQL 和知识库，适合快速测试 API 连接和提示词效果。

### 场景二：带知识库的命令行问答

```bash
# 先构建知识库
python build_knowledge.py

# 启动问答
python rag_agent.py
```

### 场景三：Web 图形界面（推荐）

```bash
.\venv\Scripts\activate     # 激活虚拟环境
python app_gradio.py
```

然后浏览器访问 `http://localhost:7860`

**界面功能：**
- 左侧历史记录侧边栏 — 查看、加载、新建、删除会话
- 右侧对话区 — 输入问题，流式回答
- 对话自动保存到数据库，刷新不丢失

### 场景四：启动 REST API

```bash
python api_service.py
```

然后测试：

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "白血病早期有哪些信号？"}'
```

### 场景五：启动 AI Agent

```bash
python agent.py
```

支持知识库检索、数学计算、时间查询。

### 场景六：Docker 一键部署

```bash
docker-compose up
```

---

## 7. 各模块详解

### 7.1 基础对话

**文件：** `basic_chat.py`

最基本的实现，约 60 行代码。直接调用 LLM API，不加知识库，纯粹靠系统提示词（System Prompt）驱动模型能力。

**工作流程：**
1. 从 `config.py` 读取 API 配置
2. 初始化 OpenAI 兼容客户端
3. 进入命令行循环接收用户输入
4. 每次请求携带完整对话历史
5. 流式/非流式返回模型回答

**适用场景：** 快速测试 API 连通性、验证提示词效果、演示 LLM 基础能力。

### 7.2 RAG 问答

**文件：** `rag_agent.py`

RAG（Retrieval-Augmented Generation，检索增强生成）版本。在基础对话之上增加了知识库检索能力。

**工作流程：**
```
用户提问
    │
    ▼
向量化用户问题 ──→ 在知识库中检索相似片段
    │                        │
    │                        ▼
    │───────── 检索到的参考资料
    │                        │
    ▼                        ▼
组装提示词（System Prompt + 参考资料 + 用户问题）
    │
    ▼
调用 LLM API ←── 返回最终回答
```

**核心组件：**
- `KnowledgeBase` 类：加载和管理知识库向量
- 余弦相似度搜索：计算问题向量与知识库片段向量的相似度
- RAG 提示词模板：将检索结果注入 System Prompt

### 7.3 Gradio Web UI

**文件：** `app_gradio.py`（新版，推荐） / `web_agent.py`（旧版）

新版 `app_gradio.py` 包含三个标签页：

**标签页一：对话（💬）**
- **历史记录侧边栏**：左侧显示所有历史会话，支持加载、新建、删除会话
- **会话持久化**：对话自动保存到 MySQL，刷新页面不会丢失历史
- 聊天机器人界面，支持流式输出
- 发送按钮 + Enter 键发送，Shift+Enter 换行
- 示例问题快速填充
- 清空当前对话按钮

**标签页二：知识库管理（📚）**
- 查看知识库状态（文档数、片段数）
- 上传新文档（.txt / .pdf）
- 删除文档
- 一键重建全部知识库

**标签页三：配置（⚙️）**
- 切换模型（从 `SUPPORTED_MODELS` 中选择）
- 调整 Temperature（温度）
- 调整 Max Tokens（最大生成长度）

### 7.4 AI Agent

**文件：** `agent.py`

基于 **LangGraph StateGraph** + OpenAI Function Calling API 实现的智能代理。大模型可以自主决定调用哪些工具来完成用户请求。

**核心架构：LangGraph StateGraph**

Agent 使用 LangGraph 的状态机构架来管理对话流程：

```
                    ┌──────────┐
                    │  用户输入  │
                    └────┬─────┘
                         ▼
              ┌──────────────────┐
              │  Agent 节点       │ ◄── 调用 LLM（含工具定义）
              │  (call_model)     │
              └────────┬─────────┘
                       │
              ┌────────▼─────────┐
              │  should_continue │ ◄── 判断是否有工具调用
              │  (条件路由)      │
              └──┬──────────┬───┘
                 │          │
         有工具调用          无工具调用
                 │          │
                 ▼          ▼
          ┌──────────┐   ┌──────┐
          │ Tools 节点│   │  END  │
          │ 执行函数  │   │ 返回  │
          └─────┬────┘   └──────┘
                │
                └──→ 返回 Agent 节点
```

**三个核心节点：**

| 节点 | 函数 | 功能 |
|------|------|------|
| `agent` | `call_model()` | 调用 LLM API，传入消息和工具定义 |
| `tools` | `call_tools()` | 解析 LLM 返回的工具调用，执行对应的函数 |
| `should_continue` | `should_continue()` | 条件路由：有工具调用则去 `tools`，否则结束 |

**Agent 状态（AgentState）：**
```python
class AgentState(TypedDict):
    messages: List[dict]  # 消息列表，包括 system/user/assistant/tool 角色
```

**三个内置工具：**

| 工具名称 | 功能 | 触发场景 |
|---------|------|---------|
| `search_knowledge_base` | 检索医学知识库 | 用户询问医学相关问题 |
| `calculator` | 执行数学计算 | 用户需要计算、数据统计 |
| `get_current_time` | 获取当前时间 | 用户询问日期时间 |

**工具定义格式（OpenAI 标准）：**

```python
{
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": "从白血病医学知识库中检索相关信息",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"}
            },
            "required": ["query"]
        }
    }
}
```

### 7.5 REST API

**文件：** `api_service.py`

使用 FastAPI 框架构建的 RESTful API 服务，提供了 6 个 HTTP 接口：

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/chat` | 非流式对话 |
| `POST` | `/chat/stream` | 流式对话（SSE 协议） |
| `GET` | `/knowledge` | 获取知识库列表 |
| `POST` | `/knowledge/upload` | 上传文档 |
| `DELETE` | `/knowledge/{file_name}` | 删除文档 |
| `GET` | `/health` | 健康检查 |

**请求/响应示例：**

```bash
# 非流式对话
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "白血病会遗传吗？",
    "session_id": "user-001",
    "temperature": 0.5
  }'

# 响应：
# {
#   "reply": "白血病不是典型的遗传性疾病...",
#   "session_id": "user-001",
#   "source": "llm"
# }

# 流式对话
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "化疗的副作用有哪些？"}'

# 响应（SSE 格式）：
# data: 化疗的常见副作用包括...
# data: ...脱发...
# data: ...恶心呕吐...
# data: [DONE]

# 健康检查
curl http://localhost:8000/health

# 响应：
# {
#   "status": "healthy",
#   "version": "1.0.0",
#   "database": "connected",
#   "knowledge_base_chunks": 1234,
#   "model": "deepseek-chat"
# }
```

**API 文档：** 启动服务后访问 `http://localhost:8000/docs` 查看交互式 Swagger 文档。

### 7.6 MCP Server

**文件：** `mcp_server.py`

MCP（Model Context Protocol）是一种用于 AI 模型与外部工具/数据源交互的标准协议。本模块实现了 MCP Server，使任何 MCP 兼容的客户端（如 Claude Desktop）都能与本项目的知识库交互。

**暴露的能力：**

| 类型 | 名称 | 说明 |
|------|------|------|
| Tool | `search_knowledge_base` | 检索知识库，返回相关片段 |
| Tool | `get_system_status` | 获取系统状态（文档数、片段数） |
| Resource | `knowledge://documents` | 知识库文档列表 |

**启动：**

```bash
python mcp_server.py
```

**MCP 协议说明：**

MCP（Model Context Protocol）是由 Anthropic 提出的开放协议，定义了 AI 模型与外部工具、数据源之间的标准通信方式。类似于"AI 界的 USB 协议"——统一了 AI 工具调用的接口标准。

MCP 的两大核心概念：
- **Tools（工具）**：模型可以调用的函数，执行具体操作
- **Resources（资源）**：模型可以读取的数据源

### 7.7 知识库构建

**文件：** `build_knowledge.py`

将 `medical_docs/` 目录下的医学文档处理后存入 MySQL 知识库。

**处理流程：**
```
medical_docs/*.txt / *.pdf
    │
    ▼
文档加载（TextLoader / PyPDFLoader）←── langchain
    │
    ▼
文本切片（RecursiveCharacterTextSplitter）←── 按段落、句子切分
    │                                   chunk_size=500, overlap=100
    ▼
TF-IDF 向量化（get_embeddings_batch）
    │
    ▼
存入 MySQL（doc_chunks 表）
    │
    ▼
向量化器保存到本地文件（tfidf_vectorizer.pkl）
```

---

## 8. 智能体概念解析

### 8.1 LLM（大语言模型）

**英文：** Large Language Model
**代表模型：** DeepSeek、GPT-4、文心一言、通义千问

大语言模型是通过海量文本数据训练而成的深度学习模型，能够理解自然语言并生成连贯的文本回复。本项目通过 API 调用远程 LLM，本地不运行模型。

**工作原理简述：**
LLM 基于 Transformer 架构，通过"预测下一个词"的方式学习语言规律。训练数据通常涵盖书籍、网页、论文等，使模型具备广泛的知识。当用户输入问题时，LLM 根据上下文和训练所学到的知识生成回答。

**本项目的使用方式：**
- 通过 `openai` 库调用 DeepSeek API（兼容 OpenAI 协议）
- 每次对话传入 System Prompt + 对话历史 + 用户问题
- 模型返回文本回答（支持流式逐字返回）

### 8.2 RAG（检索增强生成）

**英文：** Retrieval-Augmented Generation
**中文：** 检索增强生成

RAG 是一种将"信息检索"与"文本生成"相结合的技术架构。在 LLM 回答问题之前，先从知识库中检索与问题相关的信息，然后将这些信息作为参考注入提示词，使 LLM 的回答更加准确、专业。

**为什么需要 RAG？**
- LLM 的知识有截止日期（如 DeepSeek 的知识截止到 2025 年 5 月）
- LLM 可能"编造"不存在的信息（幻觉）
- 医学领域要求回答必须基于权威资料
- 企业需要让 AI 基于内部知识库回答

**RAG 流程（三段式）：**
```
[检索]  用户提问 → 向量化 → 在知识库中找最相似的片段
   ↓
[增强]  原始问题 + 检索到的片段 = 增强后的提示词
   ↓
[生成]  增强提示词 → LLM → 基于知识库的回答
```

### 8.3 Embedding（向量嵌入）

**中文：** 向量嵌入 / 文本向量化

Embedding 是将文本（如一句话、一段文章）转换为一串数字（向量）的过程。语义相似的文本会被转换成空间中距离相近的向量。

**通俗理解：**
想象每个句子都对应三维空间中的一个点。"白血病是血液癌症"和"白血病是造血系统恶性肿瘤"这两个句子在空间中的位置很近，而"今天天气很好"则离它们很远。

**本项目的两种 Embedding 策略：**

| 策略 | 方法 | 优点 | 缺点 |
|------|------|------|------|
| **TF-IDF** | 基于字符频率统计 | 免费、离线运行 | 对语义理解有限 |
| **API Embedding** | 调用 Embedding API | 语义理解更强 | 需要网络、有费用 |

**维度概念：**
- TF-IDF 向量维度取决于词汇量（本项目约 5000 维）
- API Embedding 维度固定（如 DeepSeek Embedding 为 1024 维或 2048 维）

### 8.4 TF-IDF

**英文：** Term Frequency-Inverse Document Frequency
**中文：** 词频-逆文档频率

TF-IDF 是一种经典的自然语言处理技术，用于评估一个词（或字符组合）对一篇文档的重要程度。

**计算公式（简化）：**
```
TF-IDF = (词在文档中出现的频率) × (包含该词的文档占比的倒数)
```

**在项目中的作用：**
本项目使用字符级别的 TF-IDF（`ngram_range=(2,6)`），即统计 2~6 个连续字符组成的"词"在文本中的重要性，以此构建向量来表示文本。

**为什么用字符级而不是词语级？**
中文没有天然的空格分词，字符级 n-gram 可以捕捉中文字符组合的语义特征，无需额外的分词工具。

### 8.5 Function Calling（函数调用）

**英文：** Function Calling
**又称：** Tool Use / Tool Calling

Function Calling 是 LLM 的一种能力——模型可以在回答中请求调用外部函数，而不是直接生成文本。这使 LLM 能够：
- 获取实时数据（如当前时间）
- 执行精确计算
- 检索外部知识库
- 操作外部系统

**对话 vs. Function Calling 的对比：**

| 场景 | 纯对话 | Function Calling |
|------|--------|-----------------|
| "白血病是什么？" | 直接回答 | 直接回答 |
| "3.5 × 7.2 = ？" | 可能算错 | 调用计算器精确计算 |
| "现在几点？" | 不知道（知识截止） | 调用系统时间 |
| "查一下化疗的副作用" | 基于训练知识 | 先检索知识库再回答 |

**实现原理：**
1. 开发者在 API 请求中附带工具定义（JSON Schema 格式）
2. LLM 判断是否需要调用工具
3. 如果需要，返回工具名称和参数（不是最终回答）
4. 开发者执行工具函数
5. 将工具结果返回 LLM
6. LLM 生成基于工具结果的最终回答

### 8.6 MCP 协议

**英文：** Model Context Protocol
**中文：** 模型上下文协议

MCP 是由 Anthropic 提出的开放标准协议，旨在统一 AI 模型与外部工具、数据源之间的通信方式。可以理解为"AI 界的 USB 接口"——只要双方都支持 MCP 协议，就能即插即用。

**MCP 的核心概念：**

| 概念 | 说明 | 类比 |
|------|------|------|
| **Server（服务端）** | 提供工具和资源的程序 | USB 设备（如打印机） |
| **Client（客户端）** | 连接 Server 的 AI 应用 | 电脑 USB 接口 |
| **Tool（工具）** | Server 暴露的可调用函数 | 打印机功能 |
| **Resource（资源）** | Server 暴露的可读数据 | 打印机状态信息 |

**在项目中的意义：**
本项目的 MCP Server 将知识库检索能力暴露为标准 MCP 协议接口，任何兼容 MCP 的客户端（如 Claude Desktop）都能直接使用本项目的能力，无需额外的适配代码。

### 8.7 REST API

**英文：** Representational State Transfer Application Programming Interface
**中文：** REST 风格的应用程序编程接口

REST API 是互联网上最常用的接口规范，使用 HTTP 协议进行通信，通常返回 JSON 格式数据。

**REST 设计原则：**
- 资源通过 URL 标识（如 `/knowledge`、`/chat`）
- 操作通过 HTTP 方法表示（GET 查询、POST 创建、DELETE 删除）
- 无状态：每次请求包含所有必要信息

**本项目的 API 端点设计：**
```
POST   /chat              → 创建一次对话（生成回答）
POST   /chat/stream       → 创建一次流式对话
GET    /knowledge         → 查询知识库列表
POST   /knowledge/upload  → 上传文档到知识库
DELETE /knowledge/{name}  → 删除知识库中的文档
GET    /health            → 查询服务健康状态
```

### 8.8 Prompt / System Prompt

**中文：** 提示词 / 系统提示词

Prompt 是用户输入给 LLM 的文本，用于引导模型生成期望的回答。System Prompt 是一种特殊的提示词，用于设定模型的角色、行为准则和知识范围。

**本项目的 System Prompt 包含：**
1. **角色定位**：专业的白血病健康知识顾问
2. **核心任务**：提供科学准确的科普信息
3. **能力范围**：明确列出能回答哪些问题
4. **禁止事项**：不得给药、不得确诊、不得推荐非正规疗法
5. **行为准则**：科普为主、通俗易懂、人文关怀
6. **知识来源原则**：优先基于知识库，注明数据来源

**为什么 System Prompt 如此重要？**
- 约束模型行为，避免给出危险的医疗建议
- 提升回答质量，引导模型以"科普"而非"诊疗"的口吻
- 在 RAG 模式下，注入检索到的参考资料

### 8.9 Temperature（温度）

Temperature 是 LLM 生成文本时的一个参数，控制输出结果的随机性和创造性。

| 温度值 | 效果 | 适用场景 |
|--------|------|---------|
| 0.0~0.3 | 确定、保守、总是选最可能的词 | 医疗问答、事实查询 |
| 0.4~0.7 | 平衡、有一定多样性 | 一般对话 |
| 0.8~1.0 | 创造性、随机性强 | 创意写作 |

本项目默认 `Temperature=0.3`，追求回答的准确性和可重复性。可通过 Gradio UI 的"配置"标签页或 `api_service.py` 的请求参数调整。

### 8.10 Token（令牌）

Token 是 LLM 处理文本的基本单位。一段文本会被切分成若干个 Token 输入给模型。

**Token 的中文特点：**
- 中文通常 1 个汉字 = 1~2 个 Token
- 英文通常 1 个单词 = 1~2 个 Token
- 标点符号、空格各计为 1 个 Token

**本项目的 Token 配置：**
```
MAX_TOKENS = 2048  # 每次回答最多生成 2048 个 Token
```
约合 1000~2000 个汉字。

**两个重要的 Token 概念：**
- **Input Tokens**：用户发送给模型的消息（用户问题 + 对话历史 + 参考资料）消耗的 Token
- **Output Tokens**：模型生成回答消耗的 Token，受 `max_tokens` 限制
- **Context Window（上下文窗口）**：模型能处理的最大 Token 总数。DeepSeek 支持 64K Token，远超本项目用量

### 8.11 Chunk / 文本切片

**中文：** 文本切片 / 文档分块

Chunk 是将长文档切分成小段的过程，是知识库构建的关键步骤。因为：
- LLM 的上下文窗口有限
- 向量化的效果在短文本上更好
- 检索时只需要返回最相关的片段

**切片策略（RecursiveCharacterTextSplitter）：**
```
chunk_size = 500          # 每个切片约 500 个字符
chunk_overlap = 100       # 相邻切片重叠 100 个字符
separators = ["\n\n", "\n", "。", "，", " ", ""]  # 优先在段落、句子处切分
```

**为什么需要重叠（Overlap）？**
防止重要的上下文信息恰好被切在分界处丢失。重叠区域确保关键信息至少完整出现在一个切片中。

### 8.12 向量检索与相似度搜索

**英文：** Vector Search / Similarity Search

向量检索是在向量空间中查找与查询向量最相似的向量的过程。

**本项目使用余弦相似度（Cosine Similarity）：**

```
similarity = A·B / (|A| × |B|)
```

- 余弦相似度衡量两个向量方向的"一致程度"
- 范围：-1（完全相反）~ 1（完全相同）
- 本项目阈值设为 0.3，低于此值的认为不相关

**检索流程：**
```
1. 将用户问题向量化 → query_vector
2. 计算 query_vector 与知识库所有片段的余弦相似度
3. 取相似度最高的 TOP_K 个片段（默认 3 个）
4. 过滤掉相似度低于 0.3 的片段
5. 将结果文本拼接到 System Prompt 中
```

### 8.13 SSE（Server-Sent Events）

**英文：** Server-Sent Events
**中文：** 服务器推送事件

SSE 是一种服务器向客户端推送数据的技术，用于实现流式输出。本项目在 `/chat/stream` 端点使用 SSE 实现"逐字输出"的效果。

**SSE 数据格式：**
```
data: 这是第一行内容\n\n
data: 这是第二行内容\n\n
data: [DONE]\n\n
```

**相比 WebSocket：**
- SSE 是单向的（服务器→客户端），WebSocket 是双向的
- SSE 基于 HTTP，实现更简单
- SSE 适合"推送"场景如聊天、通知

---

## 9. Docker 部署

### 9.1 构建和启动

```bash
docker-compose up
```

这将启动两个容器：
- `leukemia-mysql`：MySQL 8.0 数据库
- `leukemia-agent`：应用服务（默认启动 API 服务）

### 9.2 环境变量

在 `docker-compose.yml` 所在目录创建 `.env` 文件：

```env
DEEPSEEK_API_KEY=sk-your-key-here
```

### 9.3 访问服务

| 服务 | 地址 |
|------|------|
| API 服务 | `http://localhost:8000` |
| API 文档 | `http://localhost:8000/docs` |
| Gradio UI | `http://localhost:7860` |

---

## 10. 测试

### 10.1 运行测试

```bash
python -m pytest tests/ -v
```

### 10.2 测试用例说明

**`test_embeddings.py`（7 个用例）：**
- 测试 TF-IDF 向量化策略的批量向量化、单文本向量化
- 测试向量维度属性
- 测试空列表和未训练时的错误处理
- 验证旧版接口兼容性

**`test_rag.py`（5 个用例）：**
- 测试相似查询能否找到对应文本
- 测试 TOP_K 检索返回正确数量
- 测试不同查询返回不同结果
- 测试向量化一致性
- 测试不同文本向量的差异性

---

## 11. 常见问题

### Q1: 连接 MySQL 失败？
确保 MySQL 服务已启动，并检查 `config.py` 中的数据库配置。

```bash
# 测试数据库连接
python -c "from db import init_database; init_database()"
```

### Q2: API 调用失败 / 认证错误？
检查 `config.py` 中的 API Key 是否填写正确，是否在有效期内。

### Q3: 知识库为空？
先运行 `python build_knowledge.py` 构建知识库。如果 `medical_docs/` 目录为空，需要先放入医学文档（.txt 或 .pdf 格式）。

### Q4: Gradio 端口被占用？
修改 `config.py` 中的 `GRADIO_PORT`，或杀掉占用进程：

```bash
# Windows
netstat -ano | findstr :7860
taskkill /PID <进程ID> /F
```

### Q5: 如何更换其他大模型？
在 `config.py` 的 `SUPPORTED_MODELS` 字典中添加模型配置，然后在 Gradio UI 的"配置"标签页切换。例如添加 GPT-4o-mini：

```python
SUPPORTED_MODELS = {
    # ... 现有配置 ...
    "gpt-4o-mini": {
        "provider": "openai",
        "api_key": "sk-your-openai-key",
        "base_url": "https://api.openai.com/v1",
    },
}
```

### Q6: 如何添加更多医学文档？
直接将 .txt 或 .pdf 文件放入 `medical_docs/` 目录，然后在 Gradio UI 的"知识库管理"标签页上传，或运行：

```bash
python build_knowledge.py
```

### Q7: TF-IDF 和 API Embedding 有什么区别？

| 维度 | TF-IDF | API Embedding |
|------|--------|---------------|
| 计算位置 | 本地 | 远程 API |
| 费用 | 免费 | 按 Token 计费 |
| 是否需要网络 | 不需要 | 需要 |
| 语义理解 | 基于字符统计 | 基于深度学习 |
| 向量维度 | ~5000 | 1024~2048 |
| 适用场景 | 原型开发、离线环境 | 生产环境 |

### Q8: 如何开启详细日志？
修改 `config.py`：

```python
LOG_LEVEL = "DEBUG"  # 默认 INFO
```

### Q9: Gradio 启动报错 "TypeError: argument of type 'bool' is not iterable"？
这是 Gradio 4.44.1 版本的一个已知 bug，已在代码中通过 monkey-patch 修复（仅 Gradio 4.x 时生效）。Gradio 5.x 无需此补丁。

### Q10: 所有启动方式都需要 MySQL 吗？
不需要。只有以下功能需要 MySQL：
- RAG 知识库检索（`rag_agent.py`、`app_gradio.py` 的知识库功能）
- 知识库管理

以下功能不需要 MySQL：
- 基础对话（`basic_chat.py`）
- AI Agent 的计算和时间功能（`agent.py` 的部分功能）
- REST API 的健康检查

---

> **声明：** 本项目为知识科普工具，不能替代医生的诊断和治疗建议。如有紧急情况请及时就医。
