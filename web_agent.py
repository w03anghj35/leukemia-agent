"""
阶段 3：Web 界面版（Gradio + DeepSeek API 嵌入 + MySQL）
"""

import numpy as np
import gradio as gr
from openai import OpenAI
from config import (
    API_PROVIDER, SYSTEM_PROMPT,
    TEMPERATURE, MAX_TOKENS, TOP_K
)
from db import load_all_embeddings, get_chunk_count
from embeddings import get_embedding


# ====== 初始化 API ======
if API_PROVIDER == "deepseek":
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    model = DEEPSEEK_MODEL
else:
    from config import TONGYI_API_KEY, TONGYI_BASE_URL, TONGYI_MODEL
    client = OpenAI(api_key=TONGYI_API_KEY, base_url=TONGYI_BASE_URL)
    model = TONGYI_MODEL


# ====== 知识库（单例） ======
_kb_ids = []
_kb_texts = []
_kb_matrix = None
_kb_loaded = False


def _init_knowledge_base():
    global _kb_ids, _kb_texts, _kb_matrix, _kb_loaded
    if _kb_loaded:
        return
    count = get_chunk_count()
    if count > 0:
        _kb_ids, _kb_texts, _kb_matrix = load_all_embeddings()
        _kb_loaded = True
        print(f"知识库已加载：{count} 个片段")


def search_knowledge(query: str) -> str:
    global _kb_ids, _kb_texts, _kb_matrix, _kb_loaded
    if not _kb_loaded or _kb_matrix is None:
        _init_knowledge_base()
    if not _kb_loaded or _kb_matrix is None:
        return ""

    query_vec = get_embedding(query)

    query_norm = query_vec / np.linalg.norm(query_vec)
    db_norm = _kb_matrix / np.linalg.norm(_kb_matrix, axis=1, keepdims=True)
    scores = db_norm @ query_norm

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


# ====== 流式聊天 ======
def chat_response(message: str, history: list):
    messages = [{"role": "system", "content": build_system_prompt(message)}]

    if history:
        for user_msg, bot_msg in history[-5:]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})

    messages.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model=model,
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
        yield f"出错了: {e}"


# ====== Web UI ======
css = """
.gradio-container { max-width: 1200px !important; margin: auto; }
"""

with gr.Blocks(css=css, title="白血病健康顾问") as demo:
    gr.HTML("""
<div id="chat-resizer" style="display:none;"></div>
<script>
function fixHeight() {
    var check = setInterval(function() {
        var chat = document.querySelector('.gradio-chatbot, .gr-chatbot, [data-testid="chatbot"]');
        if (chat) {
            chat.style.setProperty('height', '700px', 'important');
            chat.style.setProperty('min-height', '700px', 'important');
            /* 内部滚动容器 */
            var wraps = chat.querySelectorAll('.wrap, .scroll-wrap');
            wraps.forEach(function(w) {
                w.style.setProperty('height', '650px', 'important');
                w.style.setProperty('min-height', '650px', 'important');
            });
            clearInterval(check);
        }
    }, 200);
}
window.addEventListener('load', fixHeight);
setTimeout(fixHeight, 500);
</script>
""")
    gr.Markdown(
        """
        # 白血病健康知识顾问
        专业的白血病健康知识科普助手。提供疾病知识、治疗常识、日常护理方面的科普信息。
        > **声明**：本助手为知识科普工具，不能替代医生的诊断和治疗建议。如有紧急情况请及时就医。
        """
    )

    gr.ChatInterface(
        fn=chat_response,
        title=None,
        description=None,
        examples=[
            "白血病早期有哪些信号？",
            "化疗期间饮食要注意什么？",
            "儿童白血病能治好吗？",
            "白血病会遗传吗？",
            "骨髓移植是怎么做的？",
        ],
    )

if __name__ == "__main__":
    demo.launch(server_name="localhost", server_port=7860)
