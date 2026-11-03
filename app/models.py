"""Build chat models from a "provider:model" string."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.config import Settings
from app.rules_model import RulesChatModel


def build_chat_model(spec: str, temperature: float = 0.0) -> BaseChatModel:
    """Return the offline model for "rules", or a provider model otherwise.

    init_chat_model imports the provider package lazily, so "openai:..." needs
    langchain-openai installed and OPENAI_API_KEY set. Nothing else changes.
    """
    if spec in ("", "rules"):
        return RulesChatModel()
    from langchain.chat_models import init_chat_model

    return init_chat_model(spec, temperature=temperature)


def build_guarded_model(settings: Settings) -> Runnable:
    """Primary model with retries, then an optional fallback model."""
    primary = build_chat_model(settings.model, settings.temperature)
    guarded: Runnable = primary.with_retry(stop_after_attempt=2, wait_exponential_jitter=True)
    if settings.fallback_model:
        backup = build_chat_model(settings.fallback_model, settings.temperature)
        guarded = guarded.with_fallbacks([backup])
    return guarded.with_config(run_name="guarded_model")
