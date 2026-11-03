import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from app.chains import LABEL_PROMPT, TicketLabel, label_chain, summary_chain, triage_chain
from app.config import Settings
from app.models import build_chat_model, build_guarded_model
from app.rules_model import RulesChatModel


def test_label_prompt_keeps_only_text_as_an_input_variable():
    # format_instructions is pre-filled with .partial(), so callers pass only "text".
    assert LABEL_PROMPT.input_variables == ["text"]
    messages = LABEL_PROMPT.invoke({"text": "hello"}).to_messages()
    assert "JSON" in messages[0].content
    assert messages[1].content == "hello"


def test_summary_chain_returns_a_string():
    chain = summary_chain(RulesChatModel())
    assert chain.invoke({"text": "Refunds take five days. Thanks."}) == "Refunds take five days."


def test_label_chain_parses_into_the_pydantic_model():
    label = label_chain(RulesChatModel()).invoke({"text": "Locked out of my account"})
    assert label == TicketLabel(category="account", urgency="normal")


def test_label_chain_raises_on_invalid_json():
    bad_model = FakeListChatModel(responses=["definitely not json"])
    with pytest.raises(OutputParserException):
        label_chain(bad_model).invoke({"text": "anything"})


def test_triage_keeps_the_input_and_adds_both_branches():
    result = triage_chain(RulesChatModel()).invoke({"text": "  Payment failed again. Card is fine.  "})
    assert result["text"] == "Payment failed again. Card is fine."
    assert result["summary"] == "Payment failed again."
    assert result["label"].category == "billing"


@pytest.mark.parametrize("text", ["", "   "])
def test_input_guard_rejects_empty_text(text):
    with pytest.raises(ValueError, match="must not be empty"):
        triage_chain(RulesChatModel()).invoke({"text": text})


def test_input_guard_rejects_oversized_text():
    with pytest.raises(ValueError, match="limit is 10"):
        triage_chain(RulesChatModel(), max_chars=10).invoke({"text": "x" * 11})


def test_build_chat_model_defaults_to_rules():
    assert isinstance(build_chat_model("rules"), RulesChatModel)
    assert isinstance(build_chat_model(""), RulesChatModel)


def test_fallback_model_answers_when_the_primary_fails():
    calls = {"primary": 0}

    def always_fails(_):
        calls["primary"] += 1
        raise ConnectionError("provider unavailable")

    primary = RunnableLambda(always_fails).with_retry(stop_after_attempt=2, wait_exponential_jitter=False)
    chain = summary_chain(primary.with_fallbacks([RulesChatModel()]))
    assert chain.invoke({"text": "Fallbacks work. Yes."}) == "Fallbacks work."
    assert calls["primary"] == 2


def test_guarded_model_uses_settings():
    guarded = build_guarded_model(Settings(model="rules", fallback_model="rules"))
    assert summary_chain(guarded).invoke({"text": "Guarded call. Extra."}) == "Guarded call."
