"""
MCP Server —— 基于 MCP 协议暴露知识库功能和系统状态

支持 MCP 客户端连接，可通过 MCP 协议调用：
  - tools: search_knowledge_base, get_system_status
  - resources: 知识库文档列表
"""

from typing import Any

import numpy as np

from db import load_all_embeddings, get_chunk_count, get_conn
from embeddings import get_embedding
from config import TOP_K
from logger import logger

try:
    from mcp.server import FastMCP

    # ========== 初始化 MCP Server ==========
    mcp = FastMCP(
        "leukemia-agent",
        description="白血病知识顾问 MCP 服务",
    )
    MCP_AVAILABLE = True

except ImportError:
    MCP_AVAILABLE = False
    logger.warning("mcp 包未安装，请执行: pip install mcp")
    # 提供桩模块方便测试
    class FastMCP:
        pass

    class MCPStub:
        def tool(self, *args, **kwargs):
            def decorator(f):
                return f
            return decorator

        def resource(self, *args, **kwargs):
            def decorator(f):
                return f
            return decorator

        def run(self, *args, **kwargs):
            logger.info("MCP Server 桩模块运行中（需要安装 mcp 包）")

    mcp = MCPStub()  # type: ignore


# ========== 全局知识库缓存 ==========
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
        logger.info(f"MCP 知识库已加载：{count} 个片段")


# ========== Tools ==========


@mcp.tool()
def search_knowledge_base(query: str, top_k: int = TOP_K) -> str:
    """从白血病医学知识库中检索相关信息

    Args:
        query: 搜索关键词或医学问题
        top_k: 返回最相关的结果数量，默认 3

    Returns:
        检索到的知识片段文本
    """
    _ensure_kb_loaded()
    if not _kb_loaded or _kb_matrix is None:
        return "知识库为空，请先运行 build_knowledge.py 构建知识库。"

    query_vec = get_embedding(query)
    query_norm = query_vec / np.linalg.norm(query_vec)
    db_norm = _kb_matrix / np.linalg.norm(_kb_matrix, axis=1, keepdims=True)
    scores = db_norm @ query_norm

    k = min(top_k, TOP_K + 2)
    top_idx = np.argsort(scores)[-k:][::-1]
    results = []
    for i in top_idx:
        if scores[i] > 0.3:
            results.append(f"[相关性 {scores[i]:.4f}]: {_kb_texts[i]}")

    if not results:
        return "未找到相关信息。"

    return "\n\n---\n\n".join(results)


@mcp.tool()
def get_system_status() -> str:
    """获取系统当前状态，包括知识库片段数、文档数等信息"""
    chunk_count = get_chunk_count()

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(DISTINCT file_name) AS doc_count FROM doc_chunks"
            )
            doc_count = cur.fetchone()["doc_count"]
    finally:
        conn.close()

    status = (
        f"知识库状态:\n"
        f"  - 文档数量: {doc_count}\n"
        f"  - 片段数量: {chunk_count}\n"
        f"  - 向量维度: {_kb_matrix.shape[1] if _kb_matrix is not None else 0}"
    )
    return status


# ========== Resources ==========


@mcp.resource("knowledge://documents")
def get_document_list() -> str:
    """获取知识库中文档列表"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_name, COUNT(*) AS cnt, MIN(created_at) AS added_at "
                "FROM doc_chunks GROUP BY file_name ORDER BY file_name"
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return "知识库为空"

    lines = ["# 知识库文档列表\n"]
    for r in rows:
        lines.append(f"- {r['file_name']}: {r['cnt']} 片段, 添加于 {r['added_at']}")

    return "\n".join(lines)


# ========== 启动入口 ==========

def main():
    logger.info("启动 MCP Server: leukemia-agent")
    mcp.run()


if __name__ == "__main__":
    main()
