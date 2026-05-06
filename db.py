"""
MySQL 数据库操作封装
提供连接管理、知识库 CRUD、对话历史 CRUD
"""

import pymysql
import pymysql.cursors
from config import (
    MYSQL_HOST, MYSQL_PORT, MYSQL_USER,
    MYSQL_PASSWORD, MYSQL_DATABASE
)


def get_conn():
    """获取数据库连接"""
    return pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DATABASE,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )


def init_database():
    """初始化数据库和表结构"""
    # 先连接 mysql 系统库，创建数据库
    conn = pymysql.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{MYSQL_DATABASE}` "
                        "DEFAULT CHARACTER SET utf8mb4 "
                        "DEFAULT COLLATE utf8mb4_unicode_ci")
        conn.commit()
    finally:
        conn.close()

    # 连接目标库，建表
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS doc_chunks (
                    id          INT AUTO_INCREMENT PRIMARY KEY,
                    file_name   VARCHAR(255)    NOT NULL,
                    chunk_index INT             NOT NULL,
                    content     TEXT            NOT NULL,
                    embedding   BLOB,
                    created_at  DATETIME        DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_file (file_name),
                    INDEX idx_created (created_at)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id          INT AUTO_INCREMENT PRIMARY KEY,
                    session_id  VARCHAR(64)     NOT NULL,
                    role        ENUM('user','assistant','system') NOT NULL,
                    content     TEXT            NOT NULL,
                    created_at  DATETIME        DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_session (session_id, created_at)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)
        conn.commit()
        print("✅ 数据库和表结构初始化完成")
    finally:
        conn.close()


# ========== 知识库操作 ==========

def insert_chunks(chunks_data: list):
    """批量插入文档片段
    chunks_data: [(file_name, chunk_index, content, embedding_bytes), ...]
    """
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            sql = ("INSERT INTO doc_chunks "
                   "(file_name, chunk_index, content, embedding) "
                   "VALUES (%s, %s, %s, %s)")
            cur.executemany(sql, chunks_data)
        conn.commit()
        print(f"  ✅ 已存入 {len(chunks_data)} 个片段到 MySQL")
    finally:
        conn.close()


def clear_knowledge_base():
    """清空知识库（重建时先清理）"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE doc_chunks")
        conn.commit()
        print("  🗑️  已清空旧知识库")
    finally:
        conn.close()


def load_all_embeddings():
    """加载所有片段的向量和文本，用于在内存中做相似度搜索
    返回: (ids, texts, embeddings_matrix)
    """
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, content, embedding FROM doc_chunks "
                "WHERE embedding IS NOT NULL "
                "ORDER BY id"
            )
            rows = cur.fetchall()

        if not rows:
            return [], [], None

        import numpy as np
        ids = [r["id"] for r in rows]
        texts = [r["content"] for r in rows]
        # BLOB → numpy float32 数组
        matrix = np.frombuffer(rows[0]["embedding"], dtype=np.float32).reshape(1, -1)
        for r in rows[1:]:
            vec = np.frombuffer(r["embedding"], dtype=np.float32).reshape(1, -1)
            matrix = np.vstack([matrix, vec])

        return ids, texts, matrix
    finally:
        conn.close()


def get_chunk_count() -> int:
    """获取知识库片段总数"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM doc_chunks")
            result = cur.fetchone()
            return result["cnt"] if result else 0
    finally:
        conn.close()


# ========== 对话历史操作 ==========

def save_message(session_id: str, role: str, content: str):
    """保存一条对话记录"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_history (session_id, role, content) "
                "VALUES (%s, %s, %s)",
                (session_id, role, content)
            )
        conn.commit()
    finally:
        conn.close()


def load_history(session_id: str, limit: int = 10):
    """加载最近 N 轮对话历史"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM chat_history "
                "WHERE session_id = %s "
                "ORDER BY id DESC LIMIT %s",
                (session_id, limit * 2)
            )
            rows = cur.fetchall()
        # 反转成时间正序
        rows.reverse()
        # 组装成 (user_msg, assistant_msg) 格式
        history = []
        i = 0
        while i < len(rows) - 1:
            if rows[i]["role"] == "user" and rows[i + 1]["role"] == "assistant":
                history.append((rows[i]["content"], rows[i + 1]["content"]))
                i += 2
            else:
                i += 1
        return history
    finally:
        conn.close()
