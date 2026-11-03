"""Stage 5: splitting, embeddings, vector stores, retrievers, cited RAG and memory."""

from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_core.documents import Document
from langchain_core.indexing import InMemoryRecordManager, index
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.fakes import scripted, tool_call
from app.retrieval import FAQ_DOCS, HashingEmbeddings, KeywordRetriever, rag_chain

# 1. Splitting: chunk_size and chunk_overlap are measured in characters by default.
handbook = Document(
    "Shipping. Orders ship within two days. Express shipping is next day.\n\n"
    "Returns. Items can be returned within 30 days. Refunds follow the return.\n\n"
    "Warranty. Hardware has a one-year warranty covering manufacturing faults.",
    metadata={"source": "handbook.md"},
)
splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=10, add_start_index=True)
chunks = splitter.split_documents([handbook])
print("chunks:", [(c.metadata["start_index"], c.page_content[:24]) for c in chunks])

# 2. Embeddings + vector store. Metadata travels with every chunk.
store = InMemoryVectorStore(embedding=HashingEmbeddings())
store.add_documents(FAQ_DOCS + chunks)
print("top-2:", [d.metadata["source"] for d in store.similarity_search("how long do refunds take", k=2)])

# 3. Top-k always returns k documents; a score threshold drops the irrelevant tail.
scored = store.similarity_search_with_score("refund", k=3)
print("scores:", [round(s, 2) for _, s in scored])
# InMemoryVectorStore has no relevance-score function, so search_type="similarity_score_threshold"
# raises NotImplementedError there. A RunnableLambda over similarity_search_with_score does the same job.
strict = RunnableLambda(
    lambda q: [d for d, score in store.similarity_search_with_score(q, k=3) if score >= 0.1], name="strict_retriever"
)
print("thresholded:", [d.metadata["source"] for d in strict.invoke("refund")])

# 4. Metadata filter and MMR (diversity over near-duplicates).
only_account = store.similarity_search("settings", k=2, filter=lambda d: d.metadata["source"] == "account.md")
print("filtered:", [d.metadata["section"] for d in only_account])
mmr = store.max_marginal_relevance_search("refunds returns billing", k=2, fetch_k=6, lambda_mult=0.7)
print("mmr:", [d.page_content[:30] for d in mmr])


# 5. Hybrid retrieval: fuse a vector ranking and a keyword ranking with reciprocal rank fusion.
def rrf(rankings: dict[str, list[Document]], k: int = 60, top: int = 2) -> list[Document]:
    scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    for docs in rankings.values():
        for rank, doc in enumerate(docs):
            key = doc.page_content
            by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return [by_key[key] for key in sorted(scores, key=scores.get, reverse=True)[:top]]


hybrid = RunnableParallel(
    vector=store.as_retriever(search_kwargs={"k": 4}),
    keyword=KeywordRetriever(docs=FAQ_DOCS + chunks, k=4),
) | RunnableLambda(rrf)
print("hybrid:", [d.page_content[:28] for d in hybrid.invoke("password reset login")])

# 6. A cited RAG chain that returns the documents next to the answer.
answerer = FakeListChatModel(responses=["Refunds take five business days [billing.md#refunds]."])
result = rag_chain(answerer, strict).invoke({"question": "How long do refunds take?"})
print("rag:", result["answer"], "| sources:", sorted({d.metadata["source"] for d in result["docs"]}))

# 7. Short-term memory: a checkpointer stores graph state per thread_id.
agent = create_agent(
    scripted([AIMessage("Nice to meet you, Ana."), AIMessage("Your name is Ana.")]),
    tools=[],
    checkpointer=InMemorySaver(),
)
thread = {"configurable": {"thread_id": "user-42"}}
agent.invoke({"messages": [("user", "My name is Ana.")]}, thread)
agent.invoke({"messages": [("user", "What is my name?")]}, thread)
history = agent.get_state(thread).values["messages"]
print("thread history:", [m.type for m in history])

# 8. Trimming keeps the system message and the newest turns that fit a budget.
long_chat = [SystemMessage("Be brief.")] + [
    msg for i in range(6) for msg in (HumanMessage(f"question {i}"), AIMessage(f"answer {i}"))
]
kept = trim_messages(long_chat, max_tokens=5, token_counter=len, strategy="last", include_system=True, start_on="human")
print("trimmed:", [m.text for m in kept])

# 9. Long-term memory: a store shared across threads, namespaced per user.
store_mem = InMemoryStore()


@tool
def remember(fact: str, runtime: ToolRuntime) -> str:
    """Save a fact about the user for future conversations."""
    runtime.store.put(("users", "42", "facts"), fact[:40], {"fact": fact})
    return "saved"


memory_agent = create_agent(
    scripted([AIMessage("", tool_calls=[tool_call("remember", {"fact": "prefers email"}, "c1")]), AIMessage("Noted.")]),
    tools=[remember],
    store=store_mem,
)
memory_agent.invoke({"messages": [("user", "Please contact me by email.")]})
print("long-term:", [item.value for item in store_mem.search(("users", "42", "facts"))])

# 10. Incremental indexing: a record manager skips unchanged chunks and deletes stale ones.
record_manager = InMemoryRecordManager(namespace="faq")
record_manager.create_schema()
fresh = InMemoryVectorStore(embedding=HashingEmbeddings())
first_run = index(FAQ_DOCS, record_manager, fresh, cleanup="incremental", source_id_key="source", key_encoder="sha256")
second_run = index(FAQ_DOCS, record_manager, fresh, cleanup="incremental", source_id_key="source", key_encoder="sha256")
edited = [FAQ_DOCS[0].model_copy(update={"page_content": "Refunds now take three business days."})]
third_run = index(edited, record_manager, fresh, cleanup="incremental", source_id_key="source", key_encoder="sha256")
print("index runs:", first_run, second_run, third_run, sep="\n  ")
