# Order Support Agent — Version 1: Local LangGraph

## Purpose

This is the baseline for our AWS agent deployment series. We implement the agent ourselves using LangGraph, then keep the business behavior the same as we compare traditional AWS hosting, individual AgentCore capabilities, AgentCore Runtime, and AgentCore Harness.

The agent answers order-status and order-details questions using two read-only tools. Order records are fabricated sample data. This is a learning application, not a production order system.

## Architecture

```text
Terminal (main.py) OR HTTP client (api.py)
                 |
                 v
          LangGraph Agent
                 |
               START
                 |
                 v
     Context management node
                 |
                 v
            LLM node <--------+
             |   |            |
        no tools | tool calls |
             |   v            |
            END  ToolNode ----+  (through context management)
                 |
         Python order tools

Checkpointer: saves graph messages and rolling summary per thread.
Model provider: Groq Developer API.
```

## Standalone project structure

```text
v01-local-langGraph/
├── README.md
├── .gitignore
└── backend/
    ├── .env.example
    ├── requirements.txt
    ├── requirements-dev.txt
    ├── model.py
    ├── tools.py
    ├── context.py
    ├── agent.py
    ├── main.py
    ├── api.py
    └── tests/
        └── test_local.py
```

Each later version will have its own backend, deployment instructions, and (when needed) infrastructure files. There is no shared-code directory or cross-version import.

## 1. Setup

Use Python 3.12 (the version used for local verification) and a Groq Developer API key from Google AI Studio.

```bash
cd v01-local-langGraph/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set your own API key in `.env`:

```env
GROQ_API_KEY=your_actual_key
MODEL_NAME=openai/gpt-oss-20b
HISTORY_TOKEN_BUDGET=800
```

The model name is configurable. If your account does not have access to this model, set a supported Groq model ID with function calling enabled. Never commit your real API key. The example file has only a placeholder. The direct dependencies are pinned to the versions used for the offline tests.

## 2. Implementations in order

### Step 1.1 — Model integration and system instructions

- Introduced `model.py` to initialize `ChatGroq`.
- Loaded model ID and API credentials from environment variables.
- Passed system and human messages to the model.
- Kept model integration separate so the provider can be replaced without rewriting the graph.

Initially, the application could answer general questions, but it had no access to actual order information.

### Step 1.2 — Basic LangGraph workflow

- Created the graph in `agent.py` using `StateGraph` and `MessagesState`.
- Added a model node and the fixed `START → llm → END` flow.
- Compiled the graph and invoked it with a user message.
- The message reducer appended the model response to the state.

### Step 1.3 — First tool and execution loop

- Defined `get_order_status(order_id)` in `tools.py` with the `@tool` decorator.
- The tool's name, description, and argument schema enable the LLM to request it.
- Used `model.bind_tools(tools)` to expose tool definitions.
- Added `ToolNode` to execute the requested tool and return its result with the tool-call ID.
- Replaced the fixed end edge with `tools_condition`.
- Returned from the tools node to the LLM, creating the LLM/tool loop.
- Added a recursion limit to prevent indefinite graph execution.

The LLM selects and requests a tool; application code executes the function.

### Step 1.4 — Multiple tools

- Added `get_order_details(order_id)`.
- Registered both tools with the model and the same `ToolNode`.
- No special node or conditional routing was needed for each new function.
- The graph supports sequential calls and batches of independent tool calls.

### Step 1.5 — Short-term memory and checkpointing

- Passed an external checkpointer to `build_agent(checkpointer)`.
- Used `InMemorySaver` only for the local baseline.
- Invoked the graph using a stable `thread_id` per conversation.
- The checkpointer saves and restores graph state across requests within the current process.
- Different thread IDs have separate state, but thread IDs do not themselves authorize access.

We can replace the checkpointer with a durable implementation on AWS while retaining the graph.

### Step 1.6 — Context trimming

- Added `context.py` and `trim_history()`.
- Used `trim_messages()` to keep recent complete turns under an approximate token budget.
- Configured `start_on="human"` and `allow_partial=False` to avoid beginning with a tool result missing its corresponding tool call.
- At this intermediate step, trimming only affected LLM input; it did not delete persisted conversation messages.

### Step 1.7 — Rolling conversation summarization

- Extended `MessagesState` with an optional `summary` field.
- Added a dedicated context management node before each model invocation (including after tool execution).
- Identified older messages excluded by the trimming strategy.
- Invoked the unbound model to combine the previous summary with that older history.
- Replaced summarized messages in the active graph state using `RemoveMessage`.
- Included the historical summary and unmodified recent messages in the next LLM request.
- Avoided a summarization invocation when there is no older history to compress.

Historical checkpoints can still retain prior raw messages. Summarization is context compaction, not permanent deletion. Model-generated summaries may omit or distort details, so current order status must always be checked with the tools.

### Step 1.8 — FastAPI integration

- Added `api.py` as an HTTP interface to the same agent.
- Initialized the agent and its checkpointer once per application process using FastAPI lifespan.
- Added `GET /health` and `POST /chat`.
- Used Pydantic to validate messages and UUID thread IDs.
- Generated a new conversation ID when the client does not supply one.
- Returned the thread ID and final response.
- Handled execution-limit errors and oversized turns without exposing provider error text.

### Step 1.9 — Finalize and test the local baseline

Consolidated the implementation into this independent version folder, added safe environment configuration, pinned the tested direct dependencies, and included executable tests for tools, context management, graph behavior, and the HTTP API. The project remains local-only.

## 3. Run the terminal agent

From `v01-local-langGraph/backend` with the virtual environment activated and the key set:

```bash
python main.py
```

Example conversation:

- What is the status of order 1001?
- What did I purchase in that order?
- How many did I purchase?
- exit

## 4. Run the HTTP backend

```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Open:

- Health: http://127.0.0.1:8000/health
- Swagger UI: http://127.0.0.1:8000/docs

Health verifies the HTTP application is running; it does not invoke the external model.

Start a new conversation:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What is the status of order 1001?"}'
```

The response includes a UUID thread ID. Copy it into the next request:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What did I purchase in that order?","thread_id":"REPLACE_WITH_RETURNED_UUID"}'
```

Omitting the thread ID starts a separate conversation.

## 5. Manual test cases

| Test            | Input                                           | Expected behavior                 |
| --------------- | ----------------------------------------------- | --------------------------------- |
| Greeting        | Hello                                           | Answers without order tool calls  |
| Status          | What is the status of order 1001?               | Shipped                           |
| Details         | What did I purchase in order 1002?              | Two headphones, total USD 150     |
| Both tools      | What did I purchase and has order 1001 shipped? | One laptop, USD 1,200, shipped    |
| Multiple orders | Compare the statuses of 1001 and 1003           | Shipped and delivered             |
| Unknown order   | Check order 9999                                | Order not found; no invented data |
| Missing ID      | Where is my order?                              | Asks for the ID                   |
| Same thread     | What did I purchase in that order?              | Refers to the prior order         |
| New thread      | What did I purchase in that order?              | Asks for the ID                   |
| Invalid request | Empty message or malformed thread ID            | HTTP 422                          |

To observe summarization, continue a conversation until the recent history exceeds the configured budget; use a lower learning budget if needed, but allow enough room for the current turn and tool results. In `main.py`, temporarily inspect `result.get("summary")` and `len(result["messages"])` after invocation. Do not log full conversation contents in a deployed application.

## 6. Run automated tests

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

The suite does not require a real model key. It runs the actual LangGraph graph, tools, trimming, and checkpointer with deterministic mocked model responses. API tests use the FastAPI test client with a mocked compiled graph.

Verification: all 14 automated tests passed under Python 3.12 using the direct dependency versions in requirements.txt. Live Gemini inference has not been verified; run the manual API tests with your own key to verify actual model behavior.

## 7. What replaces what in AWS?

| Component      | Local version                       | Next: Traditional Lambda        | AgentCore Runtime                            | AgentCore Harness                                                                     |
| -------------- | ----------------------------------- | ------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------- |
| Hosting        | Local process                       | Lambda                          | Managed Runtime                              | Underlying managed Runtime                                                            |
| HTTP interface | FastAPI                             | API Gateway plus Lambda handler | Runtime entrypoint, optional API backend     | Harness invocation API, optional API backend                                          |
| Agent loop     | LangGraph                           | LangGraph                       | LangGraph                                    | Managed orchestration                                                                 |
| Model          | Gemini                              | Gemini or Bedrock               | Gemini or Bedrock                            | Configured model                                                                      |
| Tools          | Python functions                    | Same Python functions           | Same Python functions                        | Inline tool schemas and client-side business logic, or supported managed integrations |
| Memory         | InMemorySaver                       | DynamoDBSaver                   | AgentCoreMemorySaver or another checkpointer | Managed memory integration                                                            |
| Context        | Custom trimming and rolling summary | Same code                       | Same code                                    | Managed truncation configuration                                                      |
| Secrets        | Local .env                          | Secrets Manager                 | Identity or Secrets Manager                  | Supported Identity integration                                                        |

For Version 2 we will build the same application using AWS Lambda, API Gateway, DynamoDB, IAM, Secrets Manager, and CloudWatch. We will first provision it through the console, then reproduce the infrastructure using AWS SAM.

## 8. Deliberate limitations

- The sample order data is not connected to a live business database.
- No RAG, external retrieval, MCP, vector database, frontend, or multi-agent workflow is included.
- The in-memory checkpointer is process-local and resets on restart. Use one server process; avoid simultaneous requests on the same thread.
- No authentication or thread ownership checks are included. Do not expose this backend publicly as-is.
- The token budget is approximate and covers only recent raw history; reserve separate headroom for summaries, system instructions, tool schemas, and generation. The 150-word summary is a requested length, not a hard limit.
- A failed invocation may leave checkpointed intermediate state. For this local exercise, start a new thread after an unrecoverable agent error.
- The API is non-streaming. Production deployment will require durable memory, authorization, rate limits, observability, and operational controls.
- This version does not create or deploy AWS resources.

## References

- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph memory](https://docs.langchain.com/oss/python/langgraph/add-memory)
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
