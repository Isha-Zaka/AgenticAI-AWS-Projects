from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from model import create_model
from tools import get_order_status, get_order_details


SYSTEM_PROMPT = """
You are an order support assistant.

Help customers with questions related to their orders.

Use the available tools to obtain order information.
Never invent order information.

If an order ID is required but missing, ask the customer for it.

Keep your responses clear and concise.
"""


def build_agent():
    tools = [
        get_order_status,
        get_order_details
    ]

    model = create_model()
    model_with_tools = model.bind_tools(tools)

    def call_model(state: MessagesState):
        response = model_with_tools.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"]
        ])

        return {"messages": [response]}

    builder = StateGraph(MessagesState)

    builder.add_node("llm", call_model)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "llm")

    builder.add_conditional_edges(
        "llm",
        tools_condition,
        {
            "tools": "tools",
            END: END
        }
    )

    builder.add_edge("tools", "llm")

    return builder.compile()