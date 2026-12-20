import logging

from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, StringConstraints

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from agent import build_agent
from context import ContextBudgetExceeded


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    app.state.agent = build_agent(InMemorySaver())
    yield


app = FastAPI(title="Order Support Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=2000,
        ),
    ]
    thread_id: UUID | None = None


class ChatResponse(BaseModel):
    thread_id: UUID
    response: str


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request):
    thread_id = payload.thread_id or uuid4()
    config = {
        "configurable": {"thread_id": str(thread_id)},
        "recursion_limit": 20,
    }

    try:
        result = request.app.state.agent.invoke(
            {"messages": [HumanMessage(content=payload.message)]},
            config=config,
        )
        return ChatResponse(
            thread_id=thread_id,
            response=result["messages"][-1].text,
        )
    except ContextBudgetExceeded as exc:
        raise HTTPException(
            status_code=422,
            detail="The current turn exceeds the history budget. "
                   "Start a new conversation or use a shorter request.",
        ) from exc
    except GraphRecursionError as exc:
        raise HTTPException(
            status_code=500,
            detail="Agent reached its execution limit.",
        ) from exc
    except Exception:
        # Avoid returning provider errors or credentials to users.
        logger.exception("Agent execution failed")
        raise HTTPException(
            status_code=500,
            detail="Unable to process the request.",
        )
