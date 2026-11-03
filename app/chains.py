"""LCEL chains used by the API. Each function takes any chat-model Runnable."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field


class TicketLabel(BaseModel):
    """Structured label the classifier chain must produce."""

    category: Literal["billing", "bug", "account", "other"] = Field(description="Ticket queue")
    urgency: Literal["high", "normal"] = Field(description="high only for outages or deadlines")


SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a support assistant. Summarise the customer's message in one sentence."),
        ("human", "{text}"),
    ]
)

LABEL_PARSER = PydanticOutputParser(pydantic_object=TicketLabel)

LABEL_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the support ticket. Reply with JSON only.\n{format_instructions}"),
        ("human", "{text}"),
    ]
).partial(format_instructions=LABEL_PARSER.get_format_instructions())


def make_input_guard(max_chars: int) -> Runnable[dict[str, Any], dict[str, Any]]:
    """Reject empty or oversized input before any tokens are spent."""

    def guard(payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("text must not be empty")
        if len(text) > max_chars:
            raise ValueError(f"text is {len(text)} characters; the limit is {max_chars}")
        return {**payload, "text": text}

    return RunnableLambda(guard, name="input_guard")


def summary_chain(model: Runnable) -> Runnable[dict[str, Any], str]:
    return (SUMMARY_PROMPT | model | StrOutputParser()).with_config(run_name="summary")


def label_chain(model: Runnable) -> Runnable[dict[str, Any], TicketLabel]:
    return (LABEL_PROMPT | model | LABEL_PARSER).with_config(run_name="label")


def triage_chain(model: Runnable, max_chars: int = 4000) -> Runnable[dict[str, Any], dict[str, Any]]:
    """guard -> {text, summary, label}; summary and label run in parallel."""
    return (
        make_input_guard(max_chars) | RunnablePassthrough.assign(summary=summary_chain(model), label=label_chain(model))
    ).with_config(run_name="triage")
