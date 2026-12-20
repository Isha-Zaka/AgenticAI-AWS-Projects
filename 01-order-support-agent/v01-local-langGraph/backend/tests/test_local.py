import json
import unittest
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent import build_agent
from api import app
from context import ContextBudgetExceeded, summarize_history, trim_history
from tools import get_order_details, get_order_status


def config():
    return {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": 20,
    }


def tool_call(name, order_id, call_id):
    return {"name": name, "args": {"order_id": order_id}, "id": call_id}


class ToolTests(unittest.TestCase):
    def test_status(self):
        self.assertEqual(
            get_order_status.invoke({"order_id": "1001"}), "Shipped"
        )

    def test_details(self):
        result = get_order_details.invoke({"order_id": "1002"})
        self.assertEqual(result["quantity"], 2)
        self.assertEqual(result["total_amount"], 150)

    def test_unknown_order(self):
        self.assertEqual(
            get_order_status.invoke({"order_id": "9999"}), "Order not found"
        )
        self.assertEqual(
            get_order_details.invoke({"order_id": "9999"}),
            {"error": "Order not found"},
        )


class ContextTests(unittest.TestCase):
    @patch.dict("os.environ", {"HISTORY_TOKEN_BUDGET": "200"})
    def test_trimming_keeps_tool_call_and_result_together(self):
        old = [
            HumanMessage(content="old " * 2000, id="old-user"),
            AIMessage(content="Acknowledged", id="old-ai"),
        ]
        current = [
            HumanMessage(content="Status of order 1001?", id="new-user"),
            AIMessage(
                content="",
                id="new-ai",
                tool_calls=[tool_call("get_order_status", "1001", "t1")],
            ),
            ToolMessage(content="Shipped", tool_call_id="t1", id="tool"),
        ]

        retained = trim_history(old + current)
        self.assertEqual([m.id for m in retained], [m.id for m in current])

    @patch.dict("os.environ", {"HISTORY_TOKEN_BUDGET": "30"})
    def test_oversized_turn(self):
        with self.assertRaises(ContextBudgetExceeded):
            trim_history([HumanMessage(content="long request " * 200)])

    def test_rolling_summary_input(self):
        model = MagicMock()
        model.invoke.return_value = AIMessage(content="Updated summary")
        summary = summarize_history(
            model, "Previous summary",
            [HumanMessage(content="I am tracking order 1001")],
        )
        self.assertEqual(summary, "Updated summary")
        sent = json.loads(model.invoke.call_args.args[0][-1].content)
        self.assertEqual(sent["previous_summary"], "Previous summary")
        self.assertIn("1001", sent["conversation"][0]["content"])

    def test_empty_summary_is_not_accepted(self):
        model = MagicMock()
        model.invoke.return_value = AIMessage(content="")
        with self.assertRaises(RuntimeError):
            summarize_history(model, "", [HumanMessage(content="Hello")])


class GraphTests(unittest.TestCase):
    @patch.dict("os.environ", {"HISTORY_TOKEN_BUDGET": "4000"})
    @patch("agent.create_model")
    def test_tools_memory_and_thread_isolation(self, create_model):
        model = create_model.return_value
        bound = model.bind_tools.return_value

        bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("get_order_status", "1001", "status1")
            ]),
            AIMessage(content="Order 1001 has shipped."),
            AIMessage(content="", tool_calls=[
                tool_call("get_order_details", "1001", "details1")
            ]),
            AIMessage(content="One laptop for $1,200."),
            AIMessage(content="Please provide the order ID."),
        ]

        graph = build_agent(InMemorySaver())
        first_thread = config()
        second_thread = config()

        first = graph.invoke(
            {"messages": [HumanMessage(content="Status of order 1001?")]},
            config=first_thread,
        )
        self.assertEqual(first["messages"][-1].text, "Order 1001 has shipped.")
        self.assertTrue(any(
            isinstance(m, ToolMessage) and m.content == "Shipped"
            for m in first["messages"]
        ))

        second = graph.invoke(
            {"messages": [HumanMessage(content="What did I purchase?")]},
            config=first_thread,
        )
        self.assertEqual(second["messages"][-1].text, "One laptop for $1,200.")
        self.assertEqual(len(second["messages"]), 8)

        isolated = graph.invoke(
            {"messages": [HumanMessage(content="What did I purchase?")]},
            config=second_thread,
        )
        self.assertEqual(len(isolated["messages"]), 2)

    @patch.dict("os.environ", {"HISTORY_TOKEN_BUDGET": "115"})
    @patch("agent.create_model")
    def test_summary_is_saved_and_old_active_messages_removed(self, create_model):
        model = create_model.return_value
        model.invoke.return_value = AIMessage(content="Customer is tracking order 1001.")
        bound = model.bind_tools.return_value
        bound.invoke.side_effect = [
            AIMessage(content="Acknowledged " + "word " * 40),
            AIMessage(content="I recall your order."),
        ]
        graph = build_agent(InMemorySaver())
        thread = config()

        graph.invoke(
            {"messages": [HumanMessage(content="Track order 1001 " + "word " * 35)]},
            config=thread,
        )
        result = graph.invoke(
            {"messages": [HumanMessage(content="What was my original order? " + "word " * 25)]},
            config=thread,
        )
        self.assertEqual(result["summary"], "Customer is tracking order 1001.")
        self.assertEqual(len(result["messages"]), 2)
        model.invoke.assert_called_once()
        self.assertTrue(any(
            "Historical conversation summary" in m.text
            for m in bound.invoke.call_args.args[0]
        ))

    @patch.dict("os.environ", {"HISTORY_TOKEN_BUDGET": "4000"})
    @patch("agent.create_model")
    def test_multiple_tool_calls(self, create_model):
        bound = create_model.return_value.bind_tools.return_value
        bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("get_order_status", "1001", "a"),
                tool_call("get_order_details", "1001", "b"),
            ]),
            AIMessage(content="One laptop for $1,200; shipped."),
        ]
        graph = build_agent(InMemorySaver())
        result = graph.invoke(
            {"messages": [HumanMessage(content="Status and details of order 1001?")]},
            config=config(),
        )
        tool_results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual({m.tool_call_id for m in tool_results}, {"a", "b"})
        self.assertEqual(bound.invoke.call_count, 2)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.patcher = patch("api.build_agent")
        self.graph = self.patcher.start().return_value
        self.addCleanup(self.patcher.stop)

        self.graph.invoke.return_value = {
            "messages": [AIMessage(content="Sample answer")]
        }

        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()
        self.addCleanup(self.client_context.__exit__, None, None, None)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "healthy"})

    def test_new_thread_and_followup(self):
        first = self.client.post("/chat", json={"message": "Hello"})
        self.assertEqual(first.status_code, 200)
        thread_id = first.json()["thread_id"]
        UUID(thread_id)
        self.assertEqual(first.json()["response"], "Sample answer")

        second = self.client.post(
            "/chat", json={"message": "Follow up", "thread_id": thread_id}
        )
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()["thread_id"], thread_id)
        self.assertEqual(
            self.graph.invoke.call_args.kwargs["config"]["configurable"]["thread_id"],
            thread_id,
        )

    def test_validation(self):
        for payload in (
            {"message": "   "},
            {"message": "Hi", "thread_id": "not-a-uuid"},
            {"message": "x" * 2001},
            {},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/chat", json=payload).status_code, 422)
        self.graph.invoke.assert_not_called()

    def test_oversized_context(self):
        self.graph.invoke.side_effect = ContextBudgetExceeded("too large")
        self.assertEqual(self.client.post("/chat", json={"message": "Hello"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
