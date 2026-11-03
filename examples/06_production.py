"""Stage 6: usage accounting, caching, rate limiting, run collection and an offline evaluation."""

import time

from langchain_core.caches import InMemoryCache
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.tracers.context import collect_runs

from app.chains import summary_chain, triage_chain
from app.retrieval import FAQ_DOCS, KeywordRetriever
from app.rules_model import RulesChatModel

# 1. Token accounting across every model call inside a block.
model = RulesChatModel()
with get_usage_metadata_callback() as usage:
    triage_chain(model).batch([{"text": "Refund my order."}, {"text": "The app crashes on login."}])
print("usage by model:", usage.usage_metadata)


# 2. A per-model cache: the second identical call never reaches _generate.
class CountingRules(RulesChatModel):
    calls: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


cached_model = CountingRules(cache=InMemoryCache())
chain = summary_chain(cached_model)
for _ in range(3):
    chain.invoke({"text": "Cache this sentence. Not this one."})
print("3 identical calls, model calls made:", cached_model.calls)

# 3. A token-bucket rate limiter shared by everything that uses this model instance.
limited = RulesChatModel(rate_limiter=InMemoryRateLimiter(requests_per_second=20, check_every_n_seconds=0.01))
start = time.perf_counter()
summary_chain(limited).batch([{"text": f"Message {i}."} for i in range(5)], config={"max_concurrency": 5})
print(f"5 rate-limited calls took {time.perf_counter() - start:.2f}s (about 0.2s at 20 rps)")

# 4. collect_runs captures the run tree locally, the same data a tracer sends to LangSmith.
with collect_runs() as runs:
    triage_chain(model).invoke(
        {"text": "Invoice is wrong."}, config={"metadata": {"request_id": "req-123"}, "tags": ["example"]}
    )
root = runs.traced_runs[0]
print("root run:", root.name, root.extra["metadata"]["request_id"], "children:", [c.name for c in root.child_runs])

# 5. An offline evaluation: a labelled dataset, a target and two metrics.
DATASET = [
    {"text": "I was charged twice, please refund.", "category": "billing", "urgency": "normal"},
    {"text": "Production is down for all users!", "category": "bug", "urgency": "high"},
    {"text": "Cannot log in after the password reset.", "category": "account", "urgency": "normal"},
    {"text": "Do you have a student discount?", "category": "other", "urgency": "normal"},
]
outputs = triage_chain(model).batch([{"text": row["text"]} for row in DATASET])
category_acc = sum(o["label"].category == r["category"] for o, r in zip(outputs, DATASET, strict=True)) / len(DATASET)
urgency_acc = sum(o["label"].urgency == r["urgency"] for o, r in zip(outputs, DATASET, strict=True)) / len(DATASET)
print(f"eval: category accuracy {category_acc:.2f}, urgency accuracy {urgency_acc:.2f}")

# 6. Retrieval recall@k: was the right source among the top k at all?
QUESTIONS = [("how long do refunds take", "billing.md"), ("reset my password", "account.md")]
retriever = KeywordRetriever(docs=FAQ_DOCS, k=2)
hits = sum(any(d.metadata["source"] == src for d in retriever.invoke(q)) for q, src in QUESTIONS)
print(f"recall@2: {hits / len(QUESTIONS):.2f}")
