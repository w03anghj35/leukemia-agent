"""
阶段 2：RAG 知识库版 —— DeepSeek API 嵌入 + MySQL + numpy 向量检索
"""

import numpy as np
from openai import OpenAI
from config import (
    API_PROVIDER, SYSTEM_PROMPT,
    TEMPERATURE, MAX_TOKENS, TOP_K
)
from db import load_all_embeddings, get_chunk_count
from embeddings import get_embedding


# ====== 初始化 LLM API ======
if API_PROVIDER == "deepseek":
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    model = DEEPSEEK_MODEL
else:
    from config import TONGYI_API_KEY, TONGYI_BASE_URL, TONGYI_MODEL
    client = OpenAI(api_key=TONGYI_API_KEY, base_url=TONGYI_BASE_URL)
    model = TONGYI_MODEL


# ====== 知识库（MySQL + numpy 向量检索） ======
class KnowledgeBase:
    def __init__(self):
        self.ids = []
        self.texts = []
        self.matrix = None
        self._loaded = False

    def load(self):
        count = get_chunk_count()
        if count == 0:
            print("知识库为空，请先运行: python build_knowledge.py")
            return False

        self.ids, self.texts, self.matrix = load_all_embeddings()
        self._loaded = True
        print(f"知识库加载完成：{len(self.ids)} 个片段")
        return True

    def search(self, query: str, k: int = TOP_K) -> str:
        if not self._loaded or self.matrix is None:
            return ""

        query_vec = get_embedding(query)

        query_norm = query_vec / np.linalg.norm(query_vec)
        db_norm = self.matrix / np.linalg.norm(self.matrix, axis=1, keepdims=True)
        scores = db_norm @ query_norm

        top_idx = np.argsort(scores)[-k:][::-1]
        results = [self.texts[i] for i in top_idx if scores[i] > 0.3]

        if not results:
            return ""
        return "\n\n---\n\n".join(results)


# ====== RAG 问答 ======
def ask_with_rag(query: str, kb: KnowledgeBase, history: list = None) -> str:
    context = kb.search(query)

    if context:
        rag_prompt = f"""{SYSTEM_PROMPT}

【参考资料】
以下是医学知识库中与问题相关的内容，请优先基于这些资料回答：

{context}

【回答要求】
- 严格基于参考资料中的内容回答
- 如果参考资料不足以回答，结合你的医学知识补充，但需说明"资料中未提及"
- 不确定的明确告知用户
- 最后提醒：如有紧急情况请及时就医
"""
    else:
        rag_prompt = f"""{SYSTEM_PROMPT}

【注意】
当前知识库中没有找到与问题直接相关的内容，请基于你的医学知识回答。
如果不够确定，请如实告知用户。
"""

    messages = [{"role": "system", "content": rag_prompt}]

    if history:
        for user_msg, bot_msg in history[-5:]:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})

    messages.append({"role": "user", "content": query})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"出错了: {e}"


# ====== 命令行交互 ======
def chat():
    kb = KnowledgeBase()
    if not kb.load():
        return

    history = []
    print("=" * 50)
    print("  白血病健康顾问（MySQL 知识库版）")
    print("  输入 quit 退出，输入 clear 清空对话")
    print("=" * 50)

    while True:
        user_input = input("\n你: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("再见！祝早日康复！")
            break
        if user_input.lower() == "clear":
            history = []
            print("  对话已清空")
            continue

        print("顾问: ", end="", flush=True)
        reply = ask_with_rag(user_input, kb, history)
        print(reply)
        history.append((user_input, reply))


if __name__ == "__main__":
    chat()
