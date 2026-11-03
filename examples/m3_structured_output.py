"""Masterclass M3: batch extraction with include_raw, failure triage and a validating retry."""

from langchain_core.messages import AIMessage

from app.chains import TicketLabel
from app.fakes import scripted, tool_call

tickets = ["I was double charged.", "Where is my parcel?", "Login fails with error 500."]

# The second reply invents a category outside the Literal, as real models occasionally do.
model = scripted(
    [
        AIMessage("", tool_calls=[tool_call("TicketLabel", {"category": "billing", "urgency": "normal"}, "a")]),
        AIMessage("", tool_calls=[tool_call("TicketLabel", {"category": "shipping", "urgency": "normal"}, "b")]),
        AIMessage("", tool_calls=[tool_call("TicketLabel", {"category": "bug", "urgency": "high"}, "c")]),
        # Retry for the failed item:
        AIMessage("", tool_calls=[tool_call("TicketLabel", {"category": "other", "urgency": "normal"}, "d")]),
    ]
)
labeller = model.with_structured_output(TicketLabel, include_raw=True)

# max_concurrency=1 keeps the scripted replies aligned with the inputs; real models use 8-16.
results = labeller.batch(tickets, config={"max_concurrency": 1})
failed = [i for i, r in enumerate(results) if r["parsing_error"] is not None]
print("parsed:", [r["parsed"].category if r["parsed"] else None for r in results])
print("failed items:", failed, "| error type:", type(results[failed[0]]["parsing_error"]).__name__)
print("raw output kept for debugging:", results[failed[0]]["raw"].tool_calls[0]["args"])

# Retry only the failures, telling the model what was wrong.
for i in failed:
    hint = f"{tickets[i]}\n\nYour previous label was invalid: category must be one of billing, bug, account, other."
    retry = labeller.invoke(hint)
    results[i] = retry
print("after retry:", [r["parsed"].category for r in results])
