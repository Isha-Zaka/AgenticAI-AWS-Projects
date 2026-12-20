from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent import build_agent

load_dotenv()

agent = build_agent()

result = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="What did I purchase in order 1001, "
                        "and what is its current status?"
            )
        ]
    },
    config={"recursion_limit": 10}
)

for message in result["messages"]:
    message.pretty_print()