"""Settings read from the environment once, at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # "rules" selects the offline RulesChatModel. Anything else is passed to
    # init_chat_model, e.g. "openai:gpt-5-mini" or "anthropic:claude-sonnet-4-5".
    model: str = "rules"
    # Optional second model used when the primary one raises.
    fallback_model: str = ""
    temperature: float = 0.0
    max_input_chars: int = 4000
    max_concurrency: int = 4


def load_settings() -> Settings:
    return Settings(
        model=os.getenv("LC_MODEL", "rules"),
        fallback_model=os.getenv("LC_FALLBACK_MODEL", ""),
        temperature=float(os.getenv("LC_TEMPERATURE", "0")),
        max_input_chars=int(os.getenv("LC_MAX_INPUT_CHARS", "4000")),
        max_concurrency=int(os.getenv("LC_MAX_CONCURRENCY", "4")),
    )
