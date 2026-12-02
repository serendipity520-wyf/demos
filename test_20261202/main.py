import os

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


@tool
def get_weather(city: str) -> str:
    """返回城市的示例天气。"""
    return f"{city}的天气是晴天。"


@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


tools = [get_weather, add]

model = ChatAnthropic(
    model="GLM-5.3-Flash",
    base_url="https://api.scnet.cn/api/llm/anthropic",
    api_key=os.environ["ANTHROPIC_API_KEY"],
    max_tokens=1024,
    max_retries=0,
    timeout=60,
).bind_tools(tools)


def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools, handle_tool_errors=False))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")
app = graph.compile()


def main():
    history = [SystemMessage(content="你是一个中文助手。计算或查询示例天气时使用工具，根据工具结果直接回答。")]
    while True:
        user_input = input("请输入你的问题（exit 退出）：")
        if user_input == "exit":
            break
        history.append(HumanMessage(content=user_input))
        result = app.invoke({"messages": history})
        history = result["messages"]
        print(history[-1].text)


if __name__ == "__main__":
    main()
