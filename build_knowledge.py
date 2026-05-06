"""
构建知识库 —— MySQL + DeepSeek Embedding API 版
把 medical_docs/ 下的文档处理后存入 MySQL

首次运行：python build_knowledge.py
"""

import os
from config import DOC_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from db import init_database, clear_knowledge_base, insert_chunks, get_chunk_count
from embeddings import get_embeddings_batch


def build():
    """加载文档 -> 切片 -> 向量化(API) -> 存入 MySQL"""

    # 1. 初始化数据库
    init_database()

    # 2. 检查文档目录
    if not os.path.exists(DOC_DIR):
        os.makedirs(DOC_DIR)
        print("已创建 medical_docs/ 目录，请把医学文档放进去后再运行")
        return

    # 3. 加载文档
    from langchain_community.document_loaders import TextLoader, PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    docs = []
    files_found = False
    for file in os.listdir(DOC_DIR):
        path = os.path.join(DOC_DIR, file)
        if not os.path.isfile(path):
            continue
        # 跳过非文档文件
        if not (file.endswith(".txt") or file.endswith(".pdf")):
            continue
        try:
            if file.endswith(".txt"):
                loader = TextLoader(path, encoding="utf-8")
                loaded = loader.load()
                docs.extend(loaded)
                files_found = True
                print(f"  OK 已加载: {file}")
            elif file.endswith(".pdf"):
                loader = PyPDFLoader(path)
                loaded = loader.load()
                docs.extend(loaded)
                files_found = True
                print(f"  OK 已加载: {file}")
        except Exception as e:
            print(f"  FAIL 加载失败 {file}: {e}")

    if not files_found:
        print("未找到 .txt 或 .pdf 文件，请放入 medical_docs/ 目录后重试")
        return

    print(f"\n共加载 {len(docs)} 个文档")

    # 4. 文档切片
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "，", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"已切成 {len(chunks)} 个片段")

    # 5. 通过 DeepSeek API 生成向量嵌入
    texts = [c.page_content for c in chunks]
    file_names = [c.metadata.get("source", "unknown") for c in chunks]

    print("正在计算文本向量（本地 TF-IDF）...")
    embeddings = get_embeddings_batch(texts)
    print(f"向量维度: {embeddings.shape[1]}")

    # 6. 清空旧数据，写入 MySQL
    clear_knowledge_base()

    import numpy as np
    rows_data = []
    for i, (text, emb) in enumerate(zip(texts, embeddings)):
        emb_bytes = emb.astype(np.float32).tobytes()
        rows_data.append((
            os.path.basename(file_names[i]),
            i,
            text,
            emb_bytes,
        ))

    insert_chunks(rows_data)

    total = get_chunk_count()
    print(f"\n知识库构建完成！共 {total} 个片段，可开始咨询了")


if __name__ == "__main__":
    build()
