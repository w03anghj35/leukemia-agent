"""
AI Agent —— 基于 OpenAI Function Calling API + LangGraph StateGraph
支持工具：search_knowledge_base、calculator、get_current_time
"""

import json
import math
from datetime import datetime
from typing import Any, TypedDict, List, Literal

import numpy as np
from openai import OpenAI

from config import (
    API_PROVIDER, SYSTEM_PROMPT,
    TEMPERATURE, MAX_TOKENS, TOP_K,
)
from db import load_all_embeddings, get_chunk_count
from embeddings import get_embedding
from logger import logger

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver


# ========== 初始化 API ==========
if API_PROVIDER == "deepseek":
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    model = DEEPSEEK_MODEL
else:
    from config import TONGYI_API_KEY, TONGYI_BASE_URL, TONGYI_MODEL
    client = OpenAI(api_key=TONGYI_API_KEY, base_url=TONGYI_BASE_URL)
    model = TONGYI_MODEL


# ========== 知识库初始化 ==========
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
        logger.info(f"Agent 知识库已加载：{count} 个片段")


# ========== 工具定义 ==========

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "从白血病医学知识库中检索相关信息，用于回答医学相关问题",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词或问题",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "执行数学计算，包括四则运算、科学计算等",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '2 + 2', 'sqrt(16)', '3 * 7.5'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前日期和时间",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = f"""{SYSTEM_PROMPT}

你是一个智能助手，可以使用工具来帮助用户。
当你需要医学知识时，请使用 search_knowledge_base 工具。
当用户需要计算时，请使用 calculator 工具。
当用户询问时间时，请使用 get_current_time 工具。

如果需要多次调用工具，请依次完成所有调用后再给出最终回答。
"""


# ========== 工具实现 ==========

def search_knowledge_base(query: str) -> str:
    """从知识库检索相关信息"""
    _ensure_kb_loaded()
    if not _kb_loaded or _kb_matrix is None:
        return "知识库为空，无法检索。"

    query_vec = get_embedding(query)
    query_norm = query_vec / np.linalg.norm(query_vec)
    db_norm = _kb_matrix / np.linalg.norm(_kb_matrix, axis=1, keepdims=True)
    scores = db_norm @ query_norm

    top_idx = np.argsort(scores)[-TOP_K:][::-1]
    results = [_kb_texts[i] for i in top_idx if scores[i] > 0.3]

    if not results:
        return "未找到相关信息。"

    return "\n\n".join(f"[片段 {i+1}]: {text}" for i, text in enumerate(results))


def calculator(expression: str) -> str:
    """执行数学计算"""
    try:
        allowed_names = {
            k: v for k, v in math.__dict__.items() if not k.startswith("__")
        }
        allowed_names.update({"abs": abs, "round": round, "float": float, "int": int})
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {e}"


def get_current_time() -> str:
    """获取当前时间"""
    now = datetime.now()
    return f"当前时间: {now.strftime('%Y-%m-%d %H:%M:%S')}"


# ========== 工具路由 ==========

TOOL_FUNCTIONS = {
    "search_knowledge_base": search_knowledge_base,
    "calculator": calculator,
    "get_current_time": get_current_time,
}


# ========== LangGraph Agent ==========

class AgentState(TypedDict):
    """Agent 状态：消息列表"""
    messages: List[dict]


def call_model(state: AgentState) -> dict:
    """调用 LLM 的节点"""
    messages = state["messages"]
    logger.info(f"调用 LLM（当前共 {len(messages)} 条消息）")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
    except Exception as e:
        logger.error(f"API 调用出错: {e}")
        return {"messages": messages + [{"role": "assistant", "content": f"出错了: {e}"}]}

    assistant_msg = response.choices[0].message
    # 转成可序列化的 dict
    msg_dict = {
        "role": "assistant",
        "content": assistant_msg.content or "",
    }
    if assistant_msg.tool_calls:
        msg_dict["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in assistant_msg.tool_calls
        ]
    return {"messages": messages + [msg_dict]}


def call_tools(state: AgentState) -> dict:
    """执行工具调用的节点"""
    messages = list(state["messages"])
    last_msg = messages[-1]

    for tool_call in last_msg.get("tool_calls", []):
        func_name = tool_call["function"]["name"]
        try:
            args = json.loads(tool_call["function"]["arguments"])
        except json.JSONDecodeError:
            args = {}

        if func_name in TOOL_FUNCTIONS:
            logger.info(f"  执行工具: {func_name}({args})")
            result = TOOL_FUNCTIONS[func_name](**args)
            logger.info(f"  工具结果: {str(result)[:100]}...")
        else:
            result = f"未知工具: {func_name}"

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": str(result),
        })

    return {"messages": messages}


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """判断是否还需继续调用工具"""
    last_msg = state["messages"][-1]
    if last_msg.get("tool_calls"):
        return "tools"
    return "__end__"


def build_agent_graph(max_turns: int = 5) -> StateGraph:
    """构建 LangGraph Agent 图

    Args:
        max_turns: 最大工具调用轮数（作为 recursion_limit）

    Returns:
        编译后的 StateGraph 应用
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", call_model)
    workflow.add_node("tools", call_tools)

    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END},
    )
    workflow.add_edge("tools", "agent")

    # MemorySaver 用于记录执行历史
    return workflow.compile(checkpointer=MemorySaver())


# 全局编译好的图
_agent_app = build_agent_graph()


def run_agent(user_message: str, max_turns: int = 5) -> str:
    """运行 LangGraph Agent

    Args:
        user_message: 用户消息
        max_turns: 最大工具调用轮数

    Returns:
        Agent 最终回答
    """
    initial_state: AgentState = {
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
    }

    try:
        result = _agent_app.invoke(
            initial_state,
            {
                "recursion_limit": max_turns * 2 + 2,  # agent + tools 各算一步
                "configurable": {"thread_id": "cli-session"},
            },
        )
        last_message = result["messages"][-1]
        return last_message.get("content", "") or ""
    except Exception as e:
        logger.error(f"Agent 执行出错: {e}")
        return f"Agent 执行出错: {e}"


# ========== 命令行交互 ==========

def chat():
    print("=" * 60)
    print("  AI Agent（Function Calling 版）")
    print("  支持：知识库搜索 / 数学计算 / 时间查询")
    print("  输入 quit 退出，输入 clear 清空对话")
    print("=" * 60)

    while True:
        user_input = input("\n[你]: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("再见！")
            break
        if user_input.lower() == "clear":
            print("  对话已清空（每次 Agent 调用独立）")
            continue

        print("[Agent]: ", end="", flush=True)
        reply = run_agent(user_input)
        print(reply)


if __name__ == "__main__":
    chat()
