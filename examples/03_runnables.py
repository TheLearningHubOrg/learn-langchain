"""Stage 3: the Runnable protocol - composition, config, streaming events, resilience."""

import asyncio
from operator import itemgetter

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableConfig,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from app.chains import label_chain, summary_chain, triage_chain
from app.rules_model import RulesChatModel

model = RulesChatModel()

# RunnableParallel: same input to every branch, dict of outputs back.
both = RunnableParallel(summary=summary_chain(model), label=label_chain(model))
print("parallel:", both.invoke({"text": "Refund please. Order 991."}))

# A dict literal inside a pipe is coerced to RunnableParallel; itemgetter to RunnableLambda.
word_count = {"text": itemgetter("text"), "words": itemgetter("text") | RunnableLambda(lambda t: len(t.split()))}
print("coerced dict:", (RunnableLambda(lambda x: x) | word_count).invoke({"text": "three short words"}))

# assign keeps the input keys and adds new ones; pick selects keys.
enriched = RunnablePassthrough.assign(chars=lambda x: len(x["text"]))
print("assign:", enriched.invoke({"text": "hello"}))
print("pick:", triage_chain(model).pick(["summary"]).invoke({"text": "Pick me. Not me."}))

# RunnableBranch: first matching condition wins, last item is the default.
escalate = ChatPromptTemplate.from_template("ESCALATE: {text}") | model | StrOutputParser()
routine = summary_chain(model)
router = RunnablePassthrough.assign(label=label_chain(model)) | RunnableBranch(
    (lambda x: x["label"].urgency == "high", escalate),
    routine,
)
print("branch (urgent):", router.invoke({"text": "Outage in production now. All users."}))
print("branch (normal):", router.invoke({"text": "Question about plans. Thanks."}))


# Config flows down the whole tree: tags, metadata, callbacks, max_concurrency.
class TokenCounter(BaseCallbackHandler):
    def __init__(self) -> None:
        self.tokens = 0

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.tokens += 1


counter = TokenCounter()
config: RunnableConfig = {"tags": ["demo"], "metadata": {"tenant": "acme"}, "callbacks": [counter]}
for _ in summary_chain(model).stream({"text": "Count these streamed tokens please. Done."}, config=config):
    pass
print("streamed tokens seen by callback:", counter.tokens)


# astream_events: one ordered event stream for every step in the chain.
async def show_events() -> None:
    seen = []
    async for event in triage_chain(model).astream_events({"text": "Login error. Again."}, version="v2"):
        if event["event"] in ("on_chain_start", "on_chat_model_end"):
            seen.append(f"{event['event']}:{event['name']}")
    print("events:", seen[:6])


asyncio.run(show_events())


# Retry then fall back.
def flaky(_):
    raise TimeoutError("primary timed out")


resilient = (
    RunnableLambda(flaky).with_retry(stop_after_attempt=2, wait_exponential_jitter=False).with_fallbacks([model])
)
print("fallback:", (summary_chain(resilient)).invoke({"text": "Backup answered. Fine."}))

# Every chain can describe itself.
graph = summary_chain(model).get_graph()
print("graph nodes:", [node.name for node in graph.nodes.values()])
mermaid_source = graph.draw_mermaid()  # paste into any Mermaid renderer
