"""
阶段 1：基础对话版（30 行核心代码）
直接调用 LLM API，不加知识库，纯靠提示词 + 模型能力。
适合：快速测试提示词效果、验证对话流程
"""

from openai import OpenAI
from config import (
    API_PROVIDER, SYSTEM_PROMPT,
    TEMPERATURE, MAX_TOKENS
)

# ====== 根据配置选择 API ======
if API_PROVIDER == "deepseek":
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    model = DEEPSEEK_MODEL
else:
    from config import TONGYI_API_KEY, TONGYI_BASE_URL, TONGYI_MODEL
    client = OpenAI(api_key=TONGYI_API_KEY, base_url=TONGYI_BASE_URL)
    model = TONGYI_MODEL


def chat():
    """启动命令行对话"""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("=" * 50)
    print("  白血病健康顾问（基础版）")
    print("  输入 quit 退出，输入 clear 清空对话")
    print("=" * 50)

    while True:
        user_input = input("\n👤 你: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("👋 再见！祝早日康复！")
            break
        if user_input.lower() == "clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("  对话已清空")
            continue

        messages.append({"role": "user", "content": user_input})

        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            reply = response.choices[0].message.content
            print(f"\n🤖 顾问: {reply}\n")
            messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            print(f"\n❌ 出错了: {e}\n")


if __name__ == "__main__":
    chat()
