import asyncio

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.rules_model import RulesChatModel, classify, summarise


def test_invoke_returns_ai_message_with_usage():
    reply = RulesChatModel().invoke([HumanMessage("The export button is broken. It fails every time.")])
    assert isinstance(reply, AIMessage)
    assert reply.content == "The export button is broken."
    assert reply.usage_metadata["output_tokens"] == 5
    assert reply.response_metadata["model_name"] == "rules-v1"


def test_json_mode_is_selected_by_the_system_prompt():
    reply = RulesChatModel().invoke(
        [SystemMessage("Reply with JSON only."), HumanMessage("I was charged twice, refund ASAP")]
    )
    assert reply.content == '{"category": "billing", "urgency": "high"}'


def test_stream_chunks_add_up_to_the_invoke_result():
    model = RulesChatModel()
    prompt = "Login page shows an error after the update. Nothing else changed."
    chunks = list(model.stream(prompt))
    assert len(chunks) > 2
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged = merged + chunk
    assert merged.content == model.invoke(prompt).content


def test_async_and_batch_use_the_same_logic():
    model = RulesChatModel()
    results = model.batch(["First. Second.", "Only one"])
    assert [r.content for r in results] == ["First.", "Only one"]
    async_reply = asyncio.run(model.ainvoke("Async works. Really."))
    assert async_reply.content == "Async works."


def test_summarise_truncates_long_sentences():
    text = " ".join(f"w{i}" for i in range(30))
    assert summarise(text, max_words=5) == "w0 w1 w2 w3 w4..."


def test_classify_defaults_to_other_and_normal():
    assert classify("Can you tell me about your roadmap?") == {"category": "other", "urgency": "normal"}
    assert classify("Production is down with a 500 error") == {"category": "bug", "urgency": "high"}
