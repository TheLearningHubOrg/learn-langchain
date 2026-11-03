"""A deterministic chat model that runs offline.

RulesChatModel subclasses BaseChatModel, so it behaves like any provider
model: it supports invoke, batch, stream, astream, callbacks and tracing.
It lets the starter project and its tests run without an API key.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "billing": ("invoice", "refund", "charge", "charged", "billing", "payment", "price"),
    "bug": ("error", "crash", "bug", "broken", "exception", "fails", "failing", "500"),
    "account": ("password", "login", "log in", "sign in", "account", "2fa", "locked"),
}
URGENT_KEYWORDS = ("urgent", "asap", "outage", "down", "immediately", "production")


def message_text(message: BaseMessage) -> str:
    """Plain text of a message, whether content is a string or a list of blocks."""
    return message.text


def classify(text: str) -> dict[str, str]:
    lowered = text.lower()
    category = "other"
    for name, words in CATEGORY_KEYWORDS.items():
        if any(word in lowered for word in words):
            category = name
            break
    urgency = "high" if any(word in lowered for word in URGENT_KEYWORDS) else "normal"
    return {"category": category, "urgency": urgency}


def summarise(text: str, max_words: int) -> str:
    collapsed = " ".join(text.split())
    first_sentence = re.split(r"(?<=[.!?])\s", collapsed, maxsplit=1)[0]
    words = first_sentence.split(" ")
    if len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return first_sentence


class RulesChatModel(BaseChatModel):
    """Answers with keyword rules instead of a neural network.

    - If the system prompt mentions JSON, it returns a JSON ticket label.
    - Otherwise it returns a one-sentence summary of the last human message.
    """

    max_words: int = 16
    model_name: str = "rules-v1"

    @property
    def _llm_type(self) -> str:
        return "rules"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name, "max_words": self.max_words}

    def _respond(self, messages: list[BaseMessage]) -> str:
        system = " ".join(message_text(m) for m in messages if isinstance(m, SystemMessage))
        humans = [message_text(m) for m in messages if isinstance(m, HumanMessage)]
        last_human = humans[-1] if humans else ""
        if "json" in system.lower():
            return json.dumps(classify(last_human))
        return summarise(last_human, self.max_words)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self._respond(messages)
        prompt_words = sum(len(message_text(m).split()) for m in messages)
        output_words = len(text.split())
        message = AIMessage(
            content=text,
            response_metadata={"model_name": self.model_name, "finish_reason": "stop"},
            usage_metadata={
                "input_tokens": prompt_words,
                "output_tokens": output_words,
                "total_tokens": prompt_words + output_words,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        words = self._respond(messages).split(" ")
        for index, word in enumerate(words):
            token = word if index == 0 else " " + word
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            yield chunk
        # A last empty chunk carries the metadata, like provider integrations do.
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={"model_name": self.model_name, "finish_reason": "stop"},
                chunk_position="last",
            )
        )
