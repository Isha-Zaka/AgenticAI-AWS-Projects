from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent import build_agent


def main():
    load_dotenv()
    agent = build_agent(InMemorySaver())

    config = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": 20,
    }

    print("Order Support Agent (type 'exit' to quit)")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.lower() == "exit":
            break
        if not user_input:
            continue

        result = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )

        print("Agent:", result["messages"][-1].text)


if __name__ == "__main__":
    main()
