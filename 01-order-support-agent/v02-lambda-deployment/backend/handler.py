import base64
import hashlib
import json
import logging

from functools import lru_cache
from typing import Annotated
from uuid import UUID, uuid4

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, StringConstraints, ValidationError

from agent import build_agent
from context import ContextBudgetExceeded
from memory import create_checkpointer


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class ChatRequest(BaseModel):
    message: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=2000
        )
    ]
    thread_id: UUID | None = None


@lru_cache(maxsize=1)
def get_agent():
    return build_agent(create_checkpointer())


def response(status_code, data):
    return {
        "statusCode": status_code,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(data)
    }


def lambda_handler(event, context):

    request_context = event.get("requestContext", {})
    route = event.get("routeKey")

    if route == "GET /health":
        return response(200, {"status": "healthy"})

    if route != "POST /chat":
        return response(404, {"detail": "Not found."})

    principal = (
        request_context
        .get("authorizer", {})
        .get("iam", {})
        .get("userArn")
    )

    if not principal:
        return response(401, {
            "detail": "An authenticated IAM principal is required."
        })

    try:
        raw = event.get("body") or ""

        if event.get("isBase64Encoded"):
            raw = base64.b64decode(
                raw, validate=True
            ).decode("utf-8")

        payload = ChatRequest.model_validate_json(raw)

    except (ValidationError, ValueError, UnicodeDecodeError):
        return response(422, {
            "detail": "Invalid chat request."
        })

    thread_id = payload.thread_id or uuid4()

    principal_hash = hashlib.sha256(
        principal.encode()
    ).hexdigest()

    internal_thread_id = f"{principal_hash}:{thread_id}"

    config = {
        "configurable": {
            "thread_id": internal_thread_id
        },
        "recursion_limit": 12
    }

    try:
        result = get_agent().invoke(
            {
                "messages": [
                    HumanMessage(content=payload.message)
                ]
            },
            config=config
        )

        logger.info(
            "Chat completed; request_id=%s",
            getattr(context, "aws_request_id", "unknown")
        )

        return response(200, {
            "thread_id": str(thread_id),
            "response": result["messages"][-1].text
        })

    except ContextBudgetExceeded:
        return response(422, {
            "detail": "Current turn exceeds the context budget. "
                      "Start a new thread or shorten your request."
        })

    except GraphRecursionError:
        logger.warning(
            "Agent reached execution limit; request_id=%s",
            getattr(context, "aws_request_id", "unknown")
        )

        return response(500, {
            "detail": "Agent reached its execution limit."
        })

    except Exception as exc:
        logger.exception(
            "Agent execution failed; request_id=%s error_type=%s",
            getattr(context, "aws_request_id", "unknown"),
            type(exc).__name__
        )

        return response(500, {
            "detail": "Unable to process the request."
        })