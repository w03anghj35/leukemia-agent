"""
Gradio Web UI —— 流式聊天 + 知识库管理 + 配置面板
"""

import os
import uuid

# ====== 修复 Gradio 4.44.1 / gradio_client 1.3.0 schema 生成 Bug ======
import gradio_client.utils as _gc_utils
_gc_original_fn = _gc_utils._json_schema_to_python_type
def _gc_patched_fn(schema, defs):
    if isinstance(schema, bool):
        return "str"
    return _gc_original_fn(schema, defs)
_gc_utils._json_schema_to_python_type = _gc_patched_fn
# ================================================================

import numpy as np
import gradio as gr
from openai import OpenAI

from config import (
    API_PROVIDER, SYSTEM_PROMPT,
    TEMPERATURE, MAX_TOKENS, TOP_K,
    SUPPORTED_MODELS, DOC_DIR,
    GRADIO_HOST, GRADIO_PORT,
)
from db import (
    init_database,
    load_all_embeddings, get_chunk_count,
    insert_chunks, clear_knowledge_base,
    save_message, load_history,
    get_conn,
)
from embeddings import get_embedding
from logger import logger

# ========== 初始化 LLM API ==========
if API_PROVIDER == "deepseek":
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    current_model = DEEPSEEK_MODEL
else:
    from config import TONGYI_API_KEY, TONGYI_BASE_URL, TONGYI_MODEL
    client = OpenAI(api_key=TONGYI_API_KEY, base_url=TONGYI_BASE_URL)
    current_model = TONGYI_MODEL

# ========== 全局知识库状态 ==========
_kb_ids = []
_kb_texts = []
_kb_matrix = None
_kb_norm = None   # 预归一化的向量矩阵
_kb_loaded = False


def _init_knowledge_base():
    global _kb_ids, _kb_texts, _kb_matrix, _kb_norm, _kb_loaded
    if _kb_loaded:
        return
    count = get_chunk_count()
    if count > 0:
        _kb_ids, _kb_texts, _kb_matrix = load_all_embeddings()
        _kb_norm = _kb_matrix / np.linalg.norm(_kb_matrix, axis=1, keepdims=True)
        _kb_loaded = True
        logger.info(f"知识库已加载：{count} 个片段")


def _reload_knowledge_base():
    global _kb_ids, _kb_texts, _kb_matrix, _kb_norm, _kb_loaded
    _kb_ids, _kb_texts, _kb_matrix = load_all_embeddings()
    _kb_norm = _kb_matrix / np.linalg.norm(_kb_matrix, axis=1, keepdims=True)
    _kb_loaded = len(_kb_ids) > 0
    logger.info(f"知识库重载完成：{len(_kb_ids)} 个片段")


def search_knowledge(query: str) -> str:
    global _kb_ids, _kb_texts, _kb_matrix, _kb_norm, _kb_loaded
    if not _kb_loaded or _kb_matrix is None:
        _init_knowledge_base()
    if not _kb_loaded or _kb_matrix is None:
        return ""

    query_vec = get_embedding(query)
    query_norm = query_vec / np.linalg.norm(query_vec)
    scores = _kb_norm @ query_norm

    top_idx = np.argsort(scores)[-TOP_K:][::-1]
    results = [_kb_texts[i] for i in top_idx if scores[i] > 0.3]
    if not results:
        return ""
    return "\n\n---\n\n".join(results)


def build_system_prompt(user_message: str) -> str:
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


# ========== 知识库管理函数 ==========

def get_kb_status():
    """获取知识库状态信息"""
    count = get_chunk_count()
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT file_name, COUNT(*) AS cnt "
                "FROM doc_chunks GROUP BY file_name ORDER BY file_name"
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return "知识库为空", []

    summary = f"共 {count} 个片段，{len(rows)} 个文档\n\n"
    doc_list = []
    for r in rows:
        doc_list.append(f"📄 {r['file_name']}（{r['cnt']} 片段）")
    summary += "\n".join(doc_list)
    return summary, [(r["file_name"], r["cnt"]) for r in rows]


def _get_doc_choices():
    """获取文档下拉选项"""
    _, docs = get_kb_status()
    return [d[0] for d in docs]


def _refresh_all():
    """刷新状态 + 文档列表"""
    status, docs = get_kb_status()
    choices = [d[0] for d in docs]
    return status, choices


def upload_document(file):
    """上传并处理文档"""
    if file is None:
        return "请先选择文件", _refresh_all()[0], _refresh_all()[1]

    filepath = file.name
    filename = os.path.basename(filepath)

    # 复制到 medical_docs 目录
    os.makedirs(DOC_DIR, exist_ok=True)
    dest = os.path.join(DOC_DIR, filename)
    with open(filepath, "rb") as src, open(dest, "wb") as dst:
        dst.write(src.read())

    try:
        from langchain_community.document_loaders import TextLoader, PyPDFLoader
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from config import CHUNK_SIZE, CHUNK_OVERLAP

        if filename.endswith(".txt"):
            loader = TextLoader(dest, encoding="utf-8")
            docs = loader.load()
        elif filename.endswith(".pdf"):
            loader = PyPDFLoader(dest)
            docs = loader.load()
        else:
            return f"不支持的文件格式: {filename}", _refresh_all()[0], _refresh_all()[1]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        texts = [c.page_content for c in chunks]

        # 向量化
        from embeddings import get_embeddings_batch
        embeddings = get_embeddings_batch(texts)

        # 存入数据库
        rows_data = []
        for i, (text, emb) in enumerate(zip(texts, embeddings)):
            emb_bytes = emb.astype(np.float32).tobytes()
            rows_data.append((filename, i, text, emb_bytes))

        insert_chunks(rows_data)
        _reload_knowledge_base()

        result = f"✅ {filename} 已处理，共 {len(chunks)} 个片段"
        logger.info(result)
        status, choices = _refresh_all()
        return result, status, choices

    except Exception as e:
        logger.error(f"处理文档 {filename} 失败: {e}")
        return f"❌ 处理失败: {e}", _refresh_all()[0], _refresh_all()[1]


def delete_document(file_name):
    """从知识库删除文档"""
    if not file_name:
        return "请选择要删除的文档", _refresh_all()[0], _refresh_all()[1]

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM doc_chunks WHERE file_name = %s", (file_name,))
            deleted = cur.rowcount
        conn.commit()
    finally:
        conn.close()

    _reload_knowledge_base()
    logger.info(f"已删除文档 {file_name}，共 {deleted} 个片段")
    result = f"✅ 已删除 {file_name}（{deleted} 个片段）"
    status, choices = _refresh_all()
    return result, status, choices


# ========== 聊天函数 ==========

def chat_response(message, history):
    """流式聊天响应"""
    messages = [{"role": "system", "content": build_system_prompt(message)}]

    if history:
        for user_msg, bot_msg in history[-5:]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})

    messages.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model=current_model,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=True,
        )
        reply = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                reply += chunk.choices[0].delta.content
                yield reply
    except Exception as e:
        logger.error(f"聊天 API 错误: {e}")
        yield f"出错了: {e}"


def restore_chat(sid):
    """页面加载时从数据库恢复对话历史"""
    try:
        if not sid:
            sid = str(uuid.uuid4())
        history = load_history(sid, limit=30)
        return sid, history
    except Exception as e:
        logger.error(f"恢复对话历史失败: {e}")
        return str(uuid.uuid4()), []


def respond(message, chat_history, session_id):
    """处理用户消息并流式返回（持久化到数据库）"""
    chat_history = chat_history or []
    if not message.strip():
        yield chat_history, ""
        return
    # 先添加用户消息到历史并立即显示
    chat_history = list(chat_history) + [(message, "")]
    yield chat_history, ""
    # 再请求 API
    full_reply = ""
    try:
        for partial in chat_response(message, chat_history[:-1] if chat_history else []):
            full_reply = partial
            yield chat_history[:-1] + [(message, full_reply)], ""
    except Exception as e:
        logger.error(f"respond 错误: {e}", exc_info=True)
        full_reply = f"出错了: {e}"
        yield chat_history[:-1] + [(message, full_reply)], ""
    # 流式完成后持久化到数据库
    if session_id:
        save_message(session_id, "user", message)
        save_message(session_id, "assistant", full_reply)
    yield chat_history[:-1] + [(message, full_reply)], ""


def rebuild_knowledge_base():
    """重建知识库（重跑 build_knowledge.py 逻辑）"""
    clear_knowledge_base()

    from build_knowledge import build
    build()

    _reload_knowledge_base()
    status, choices = _refresh_all()
    return "✅ 知识库重建完成", status, choices


# ========== Web UI ==========

css = """
.gradio-container { max-width: 1400px !important; margin: auto; }
.detail-text { font-size: 14px; color: #666; }
"""

with gr.Blocks(css=css, title="白血病健康顾问", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🏥 白血病健康知识顾问
        专业的白血病健康知识科普助手。提供疾病知识、治疗常识、日常护理方面的科普信息。
        > **声明**：本助手为知识科普工具，不能替代医生的诊断和治疗建议。如有紧急情况请及时就医。
        """
    )

    with gr.Tab("💬 对话"):
        chatbot = gr.Chatbot(label="对话", height=500)
        session_id = gr.State()
        with gr.Row():
            msg = gr.Textbox(
                label="输入你的问题",
                placeholder="请输入关于白血病的问题...（按 Enter 发送）",
                lines=1,
                scale=1,
                container=False,
            )
            send_btn = gr.Button("发送", variant="primary", min_width=80, size="sm")
        clear = gr.Button("🗑️ 清空对话")

        # 示例问题
        gr.Markdown("##### 示例问题")
        with gr.Row():
            ex1 = gr.Button("白血病早期有哪些信号？")
            ex2 = gr.Button("化疗期间饮食要注意什么？")
            ex3 = gr.Button("儿童白血病能治好吗？")
        with gr.Row():
            ex4 = gr.Button("白血病会遗传吗？")
            ex5 = gr.Button("骨髓移植是怎么做的？")

        # 事件绑定
        msg.submit(
            fn=respond,
            inputs=[msg, chatbot, session_id],
            outputs=[chatbot, msg],
        )
        send_btn.click(
            fn=respond,
            inputs=[msg, chatbot, session_id],
            outputs=[chatbot, msg],
        )

        clear.click(
            fn=lambda: [],
            outputs=[chatbot],
        )

        # 页面加载时初始化会话 ID
        demo.load(
            fn=restore_chat,
            inputs=[session_id],
            outputs=[session_id, chatbot],
        )

        # 示例按钮
        ex1.click(fn=lambda: "白血病早期有哪些信号？", outputs=[msg])
        ex2.click(fn=lambda: "化疗期间饮食要注意什么？", outputs=[msg])
        ex3.click(fn=lambda: "儿童白血病能治好吗？", outputs=[msg])
        ex4.click(fn=lambda: "白血病会遗传吗？", outputs=[msg])
        ex5.click(fn=lambda: "骨髓移植是怎么做的？", outputs=[msg])

    with gr.Tab("📚 知识库管理"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 知识库状态")
                kb_status = gr.Textbox(
                    label="当前状态",
                    lines=10,
                    interactive=False,
                )
                refresh_btn = gr.Button("🔄 刷新状态")

            with gr.Column(scale=1):
                gr.Markdown("### 上传文档")
                upload_file = gr.File(label="选择文件（.txt / .pdf）")
                upload_btn = gr.Button("📤 上传并处理")
                upload_result = gr.Textbox(label="处理结果", lines=3, interactive=False)

                gr.Markdown("### 删除文档")
                doc_list = gr.Dropdown(label="选择文档", choices=[])
                delete_btn = gr.Button("🗑️ 删除文档")
                delete_result = gr.Textbox(label="删除结果", lines=2, interactive=False)

                gr.Markdown("### 重建知识库")
                rebuild_btn = gr.Button("🔄 重建全部知识库")
                rebuild_result = gr.Textbox(label="重建结果", lines=5, interactive=False)

        # 初始化状态
        demo.load(
            fn=_refresh_all,
            outputs=[kb_status, doc_list],
        )

        # 刷新按钮
        refresh_btn.click(
            fn=_refresh_all,
            outputs=[kb_status, doc_list],
        )

        # 上传文档
        upload_btn.click(
            fn=upload_document,
            inputs=upload_file,
            outputs=[upload_result, kb_status, doc_list],
        )

        # 删除文档
        delete_btn.click(
            fn=delete_document,
            inputs=doc_list,
            outputs=[delete_result, kb_status, doc_list],
        )

        # 重建知识库
        rebuild_btn.click(
            fn=rebuild_knowledge_base,
            outputs=[rebuild_result, kb_status, doc_list],
        )

    with gr.Tab("⚙️ 配置"):
        gr.Markdown("### 模型设置")
        model_choices = list(SUPPORTED_MODELS.keys())
        model_dropdown = gr.Dropdown(
            choices=model_choices,
            value=current_model,
            label="选择模型",
        )

        temp_slider = gr.Slider(
            minimum=0.0, maximum=1.0, value=TEMPERATURE, step=0.1,
            label="温度（Temperature）",
        )

        max_tokens_input = gr.Number(
            value=MAX_TOKENS, label="最大 Token 数", precision=0,
        )

        save_config_btn = gr.Button("💾 保存配置")
        config_status = gr.Textbox(label="状态", lines=1, interactive=False)

        # 配置保存（当前会话有效）
        def save_config(model, temp, max_tok):
            global current_model, TEMPERATURE, MAX_TOKENS
            current_model = model
            TEMPERATURE = temp
            MAX_TOKENS = int(max_tok)
            logger.info(f"配置已更新: model={model}, temp={temp}, max_tokens={max_tok}")
            return f"✅ 配置已保存（当前会话有效）：模型={model}，温度={temp}，最大Token={max_tok}"

        save_config_btn.click(
            fn=save_config,
            inputs=[model_dropdown, temp_slider, max_tokens_input],
            outputs=config_status,
        )


if __name__ == "__main__":
    init_database()
    logger.info(f"启动 Gradio Web UI: {GRADIO_HOST}:{GRADIO_PORT}")
    demo.queue()
    demo.launch(server_name=GRADIO_HOST, server_port=GRADIO_PORT)
