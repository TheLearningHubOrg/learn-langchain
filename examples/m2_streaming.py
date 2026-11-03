"""Masterclass M2: turn astream_events into Server-Sent Events with a final usage event."""

import asyncio
import json

from app.chains import triage_chain
from app.rules_model import RulesChatModel


def sse(event: str, data: object) -> str:
    """One SSE frame: event name, JSON payload, blank line terminator."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def triage_events(text: str):
    chain = triage_chain(RulesChatModel())
    summary_run_ids: set[str] = set()
    async for ev in chain.astream_events({"text": text}, version="v2"):
        kind, name = ev["event"], ev.get("name")
        if kind == "on_chain_start" and name == "summary":
            summary_run_ids.add(ev["run_id"])
        # Summary and label stream concurrently and their tokens interleave. Only tokens whose
        # ancestor is the summary run belong in the "token" stream.
        elif kind == "on_chat_model_stream" and summary_run_ids & set(ev["parent_ids"]):
            if ev["data"]["chunk"].text:
                yield sse("token", ev["data"]["chunk"].text)
        elif kind == "on_chain_end" and name == "label":
            yield sse("label", ev["data"]["output"].model_dump())
        elif kind == "on_chain_end" and name == "triage":
            yield sse("done", {"summary": ev["data"]["output"]["summary"]})


async def main() -> None:
    frames = [frame async for frame in triage_events("Refund my order. It arrived broken.")]
    print("".join(frames[:2]), end="")
    names = [f.split("\n", 1)[0].removeprefix("event: ") for f in frames]
    print("event sequence:", names)


asyncio.run(main())
