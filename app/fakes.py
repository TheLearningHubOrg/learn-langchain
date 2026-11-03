"""Offline stand-ins for tool-calling models, used by examples and tests."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedToolModel(GenericFakeChatModel):
    """Replays a fixed list of AIMessages, tool calls included.

    GenericFakeChatModel raises NotImplementedError from bind_tools, which
    create_agent calls on every model turn. The script already holds the tool
    calls, so binding is a no-op here.
    """

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedToolModel:
        return self


def tool_call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def scripted(turns: Iterable[AIMessage]) -> ScriptedToolModel:
    return ScriptedToolModel(messages=iter(list(turns)))
