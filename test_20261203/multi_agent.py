from pathlib import Path
from typing import TypedDict

import httpx
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


class Plan(BaseModel):
    """主 Agent 分配给两位从 Agent 的任务。"""

    explain: str = Field(description="讲解 Agent 要说明的概念和例子")
    practice: str = Field(description="练习 Agent 要考查的知识点和题型")


class State(TypedDict, total=False):
    topic: str
    plan: Plan
    lesson: str
    exercise: str
    answer: str


key_file = Path.home() / "Desktop" / "MyApiKey.txt"
config = dict(line.split("：", 1) for line in key_file.read_text(encoding="utf-8-sig").splitlines())
model = ChatOpenAI(
    model="claude-haiku-4-5",
    base_url=config["ANTHROPIC_BASE_URL"].strip().rstrip("/") + "/v1",
    api_key=config["ANTHROPIC_AUTH_TOKEN"].strip(),
    http_client=httpx.Client(trust_env=False),
    http_async_client=httpx.AsyncClient(trust_env=False),
    http_socket_options=(),
    max_retries=0,
    timeout=60,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "{role}"),
    ("human", "学习主题：{topic}\n{task}"),
])
supervisor = prompt.partial(role="你是学习小组的主 Agent，负责分工和审稿。面向初学者，用中文回答。")
planner = supervisor | model.bind_tools([Plan], tool_choice="Plan")
editor = supervisor | model
teacher = prompt.partial(role="你是讲解 Agent。用一个具体例子讲清概念，控制在一段话内。") | model
coach = prompt.partial(role="你是练习 Agent。出一道紧扣主题的练习题，并给出参考答案和理由。") | model


def assign(state: State):
    reply = planner.invoke({
        "topic": state["topic"],
        "task": "写两条派工指令，每人一句。分别指定讲解重点和练习目标，答案留给对应的 Agent 写。",
    })
    return {"plan": Plan(**reply.tool_calls[0]["args"])}


def explain(state: State):
    reply = teacher.invoke({"topic": state["topic"], "task": state["plan"].explain})
    return {"lesson": reply.text}


def practice(state: State):
    reply = coach.invoke({"topic": state["topic"], "task": state["plan"].practice})
    return {"exercise": reply.text}


def summarize(state: State):
    task = (
        f"讲解稿：\n{state['lesson']}\n\n练习稿：\n{state['exercise']}\n\n"
        "核对例子和答案，只输出最终学习卡：一段讲解、一道练习、一份参考答案。"
    )
    return {"answer": editor.invoke({"topic": state["topic"], "task": task}).text}


builder = StateGraph(State)
builder.add_node("assign", assign)
builder.add_node("explain", explain)
builder.add_node("practice", practice)
builder.add_node("summarize", summarize)
builder.add_edge(START, "assign")
builder.add_edge("assign", "explain")
builder.add_edge("assign", "practice")
builder.add_edge(["explain", "practice"], "summarize")
builder.add_edge("summarize", END)
graph = builder.compile()


if __name__ == "__main__":
    topic = input("请输入学习主题：").strip()
    result = graph.invoke({"topic": topic})
    print(f"\n[主 Agent 分工]\n讲解 Agent：{result['plan'].explain}\n练习 Agent：{result['plan'].practice}")
    print(f"\n[主 Agent 汇总]\n{result['answer']}")
