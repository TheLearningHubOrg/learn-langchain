"""Masterclass M4: a custom LangGraph workflow with checkpoints, interrupts, retries, Send and time travel."""

import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, interrupt

from app.rules_model import classify


class Ticket(TypedDict):
    text: str
    category: str
    draft: str
    approved: bool
    log: Annotated[list[str], operator.add]  # reducer: node updates are appended, not overwritten


attempts = {"draft": 0}


def label(state: Ticket) -> dict:
    return {"category": classify(state["text"])["category"], "log": ["label"]}


def draft(state: Ticket) -> dict:
    attempts["draft"] += 1
    if attempts["draft"] == 1:
        raise ConnectionError("provider timeout")  # the retry policy absorbs this
    return {"draft": f"[{state['category']}] We are looking into: {state['text']}", "log": ["draft"]}


def review(state: Ticket) -> dict:
    decision = interrupt({"draft": state["draft"], "question": "Send this reply?"})
    return {"approved": decision == "yes", "log": [f"review:{decision}"]}


def route_after_review(state: Ticket) -> str:
    return "send" if state["approved"] else END


def send(state: Ticket) -> dict:
    return {"log": ["send"]}


builder = StateGraph(Ticket)
builder.add_node("label", label)
builder.add_node("draft", draft, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.01))
builder.add_node("review", review)
builder.add_node("send", send)
builder.add_edge(START, "label")
builder.add_edge("label", "draft")
builder.add_edge("draft", "review")
builder.add_conditional_edges("review", route_after_review, ["send", END])
builder.add_edge("send", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "ticket-9"}}
first = graph.invoke({"text": "Refund for order 9 please.", "log": []}, config)
print("paused with:", first["__interrupt__"][0].value["question"], "| draft attempts:", attempts["draft"])
print("next node:", graph.get_state(config).next)

final = graph.invoke(Command(resume="yes"), config)
print("log:", final["log"])

# Time travel: every super-step is a checkpoint you can list and fork from.
history = list(graph.get_state_history(config))
print("checkpoints:", len(history), "| steps:", [h.next for h in reversed(history)])
before_review = next(h for h in history if h.next == ("review",))
forked = graph.update_state(before_review.config, {"draft": "[billing] Edited by a human."})
graph.invoke(None, forked)  # replays from the fork and pauses at the interrupt again
latest = graph.get_state(config)
print("forked branch:", latest.values["draft"], "| waiting at:", latest.next)


# Map-reduce with Send: one worker per item, results merged by the reducer.
class Batch(TypedDict):
    texts: list[str]
    labels: Annotated[list[str], operator.add]


def fan_out(state: Batch) -> list[Send]:
    return [Send("label_one", {"text": t}) for t in state["texts"]]


def label_one(item: dict) -> dict:
    return {"labels": [classify(item["text"])["category"]]}


mr = StateGraph(Batch)
mr.add_node("label_one", label_one)
mr.add_conditional_edges(START, fan_out, ["label_one"])
mr.add_edge("label_one", END)
print("map-reduce:", mr.compile().invoke({"texts": ["refund", "crash", "password"], "labels": []})["labels"])
