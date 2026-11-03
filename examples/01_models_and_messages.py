"""Stage 1: chat models, messages, and the three ways to call a model.

Runs offline with RulesChatModel. Set LC_MODEL=openai:gpt-5-mini (and install
langchain-openai) to run the same code against a hosted model.
"""

import asyncio
import os

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.models import build_chat_model

model = build_chat_model(os.getenv("LC_MODEL", "rules"))

# 1. invoke: one input, one AIMessage back.
messages = [
    SystemMessage("You are a support assistant."),
    HumanMessage("My parcel arrived damaged. The box was crushed."),
]
reply = model.invoke(messages)
assert isinstance(reply, AIMessage)
print("content:      ", reply.content)
print("text:         ", reply.text)  # property in 1.x; a str even when content is a list of blocks
print("content_blocks:", reply.content_blocks)  # provider-neutral typed blocks
print("usage:        ", reply.usage_metadata)

# 2. A plain string is shorthand for [HumanMessage(string)].
print("string input: ", model.invoke("Short question. Ignored tail.").content)

# 3. stream: AIMessageChunk objects; "+" merges them.
merged = None
for chunk in model.stream("Streaming sends partial tokens. Then it stops."):
    print(f"[{chunk.content}]", end="")
    merged = chunk if merged is None else merged + chunk
print()
print("merged:       ", merged.content)

# 4. batch: many inputs, run concurrently on a thread pool.
answers = model.batch(["One. Two.", "Three. Four."], config={"max_concurrency": 2})
print("batch:        ", [a.content for a in answers])


# 5. Every sync method has an async twin: ainvoke, astream, abatch.
async def main() -> None:
    first, second = await asyncio.gather(model.ainvoke("Async A. x"), model.ainvoke("Async B. y"))
    print("async:        ", first.content, second.content)


asyncio.run(main())
