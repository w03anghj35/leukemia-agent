"""
FastAPI REST API —— 提供对话、知识库管理、健康检查等接口
"""

import os
import uuid
from typing import Optional
from contextlib import asynccontextmanager

import numpy as np
from openai import OpenAI

try:
    from fastapi import FastAPI, UploadFile, File, Form, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn
except ImportError:
    print("请安装 fastapi 和 uvicorn: pip install fastapi uvicorn")
    raise

from config import (
    API_PROVIDER, SYSTEM_PROMPT,
    TEMPERATURE, MAX_TOKENS, TOP_K,
    SUPPORTED_MODELS, API_HOST, API_PORT,
    DOC_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
)
from db import (
    load_all_embeddings, get_chunk_count,
    insert_chunks, clear_knowledge_base,
    get_conn,
)
from embeddings import get_embedding, get_embeddings_batch
from logger import logger


# ========== 初始化 LLM ==========
if API_PROVIDER == "deepseek":
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    current_model = DEEPSEEK_MODEL
else:
    from config import TONGYI_API_KEY, TONGYI_BASE_URL, TONGYI_MODEL
    client = OpenAI(api_key=TONGYI_API_KEY, base_url=TONGYI_BASE_URL)
    current_model = TONGYI_MODEL


# ========== 知识库全局缓存 ==========
_kb_ids = []
_kb_texts = []
_kb_matrix = None
_kb_loaded = False


def _ensure_kb_loaded():
    global _kb_ids, _kb_texts, _kb_matrix, _kb_loaded
    if _kb_loaded:
        return
    count = get_chunk_count()
    if count > 0:
        _kb_ids, _kb_texts, _kb_matrix = load_all_embeddings()
        _kb_loaded = True
        logger.info(f"API 知识库已加载：{count} 个片段")


def _reload_kb():
    global _kb_ids, _kb_texts, _kb_matrix, _kb_loaded
    _kb_ids, _kb_texts, _kb_matrix = load_all_embeddings()
    _kb_loaded = len(_kb_ids) > 0


def search_knowledge(query: str) -> str:
    _ensure_kb_loaded()
    if not _kb_loaded or _kb_matrix is None:
        return ""

    query_vec = get_embedding(query)
    query_norm = query_vec / np.linalg.norm(query_vec)
    db_norm = _kb_matrix / np.linalg.norm(_kb_matrix, axis=1, keepdims=True)
    scores = db_norm @ query_norm

    top_idx = np.argsort(scores)[-TOP_K:][::-1]
    results = [_kb_texts[i] for i in top_idx if scores[i] > 0.3]
    return "\n\n---\n\n".join(results) if results else ""


# ========== Pydantic 模型 ==========


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    source: str


class KnowledgeItem(BaseModel):
    id: int
    file_name: str
    chunk_index: int
    content: str


# ========== FastAPI 应用 ==========


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时加载知识库
    _ensure_kb_loaded()
    logger.info("API 服务已启动")
    yield
    logger.info("API 服务已关闭")


app = FastAPI(
    title="白血病健康顾问 API",
    description="白血病知识顾问 REST API，提供对话、知识库管理功能",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== 对话接口 ==========


def _build_chat_prompt(user_message: str) -> str:
    context = search_knowledge(user_message)
    if context:
        return f"""{SYSTEM_PROMPT}

【参考资料】
以下是医学知识库中与当前问题相关的内容，请优先基于这些资料回答：

{context}

【回答要求】
- 严格基于参考资料中的内容回答
- 不确定的明确告知
- 最后提醒：如有紧急情况请及时就医
"""
    return SYSTEM_PROMPT


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """非流式对话接口"""
    session_id = request.session_id or str(uuid.uuid4())
    model = request.model or current_model
    temperature = request.temperature or TEMPERATURE
    max_tokens = request.max_tokens or MAX_TOKENS

    system_content = _build_chat_prompt(request.message)
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": request.message},
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        reply = response.choices[0].message.content
        return ChatResponse(reply=reply, session_id=session_id, source="llm")
    except Exception as e:
        logger.error(f"Chat API 错误: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式对话接口（SSE）"""
    from fastapi.responses import StreamingResponse

    session_id = request.session_id or str(uuid.uuid4())
    model = request.model or current_model
    temperature = request.temperature or TEMPERATURE
    max_tokens = request.max_tokens or MAX_TOKENS

    system_content = _build_chat_prompt(request.message)
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": request.message},
    ]

    async def generate():
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield f"data: {chunk.choices[0].delta.content}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {e}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ========== 知识库管理接口 ==========


@app.get("/knowledge")
async def list_knowledge():
    """获取知识库列表"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, file_name, chunk_index, content "
                "FROM doc_chunks ORDER BY file_name, chunk_index"
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    # 按文档分组
    docs = {}
    for r in rows:
        fn = r["file_name"]
        if fn not in docs:
            docs[fn] = {"file_name": fn, "chunks": [], "total_chunks": 0}
        docs[fn]["chunks"].append({
            "id": r["id"],
            "chunk_index": r["chunk_index"],
            "content_preview": r["content"][:100] + ("..." if len(r["content"]) > 100 else ""),
        })
        docs[fn]["total_chunks"] += 1

    return {
        "total_docs": len(docs),
        "total_chunks": len(rows),
        "documents": list(docs.values()),
    }


@app.post("/knowledge/upload")
async def upload_knowledge(file: UploadFile = File(...)):
    """上传文档到知识库"""
    filename = file.filename
    if not (filename.endswith(".txt") or filename.endswith(".pdf")):
        raise HTTPException(status_code=400, detail=f"不支持的文件格式: {filename}")

    # 保存文件
    os.makedirs(DOC_DIR, exist_ok=True)
    dest = os.path.join(DOC_DIR, filename)
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)

    try:
        from langchain_community.document_loaders import TextLoader, PyPDFLoader
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        if filename.endswith(".txt"):
            loader = TextLoader(dest, encoding="utf-8")
            docs = loader.load()
        else:
            loader = PyPDFLoader(dest)
            docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        texts = [c.page_content for c in chunks]

        # 向量化并存入 MySQL
        embeddings = get_embeddings_batch(texts)
        rows_data = []
        for i, (text, emb) in enumerate(zip(texts, embeddings)):
            emb_bytes = emb.astype(np.float32).tobytes()
            rows_data.append((filename, i, text, emb_bytes))

        insert_chunks(rows_data)
        _reload_kb()

        logger.info(f"API 上传文档 {filename}，共 {len(chunks)} 片段")
        return {
            "message": f"文档 {filename} 已处理",
            "chunks": len(chunks),
            "file_name": filename,
        }
    except Exception as e:
        logger.error(f"处理文档失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/knowledge/{file_name:path}")
async def delete_knowledge(file_name: str):
    """删除知识库中的文档"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM doc_chunks WHERE file_name = %s", (file_name,))
            deleted = cur.rowcount
        conn.commit()
    finally:
        conn.close()

    _reload_kb()

    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"文档 {file_name} 未找到")

    logger.info(f"API 删除文档 {file_name}，共 {deleted} 片段")
    return {"message": f"已删除 {file_name}", "deleted_chunks": deleted}


# ========== 健康检查 ==========


@app.get("/health")
async def health_check():
    """健康检查接口"""
    try:
        chunk_count = get_chunk_count()
        db_ok = True
    except Exception:
        chunk_count = 0
        db_ok = False

    return {
        "status": "healthy" if db_ok else "degraded",
        "version": "1.0.0",
        "database": "connected" if db_ok else "disconnected",
        "knowledge_base_chunks": chunk_count,
        "model": current_model,
    }


# ========== 启动入口 ==========

if __name__ == "__main__":
    logger.info(f"启动 API 服务: {API_HOST}:{API_PORT}")
    uvicorn.run(
        "api_service:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
        log_level="info",
    )
