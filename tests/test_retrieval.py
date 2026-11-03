"""Stage 5 exercise solution: retrieval over the FAQ corpus and a cited RAG chain."""

from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from app.retrieval import FAQ_DOCS, HashingEmbeddings, KeywordRetriever, format_docs, rag_chain, tokens


def make_store() -> InMemoryVectorStore:
    store = InMemoryVectorStore(embedding=HashingEmbeddings())
    store.add_documents(FAQ_DOCS)
    return store


def test_tokens_strip_plurals():
    assert tokens("Refunds, Invoices!") == ["refund", "invoice"]


def test_top_document_for_refund_is_billing():
    top = make_store().as_retriever(search_kwargs={"k": 1}).invoke("refund")
    assert top[0].metadata["source"] == "billing.md"


def test_embeddings_are_unit_length_and_deterministic():
    emb = HashingEmbeddings(size=64)
    a, b = emb.embed_query("reset password"), emb.embed_query("reset password")
    assert a == b
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9


def test_keyword_retriever_returns_nothing_for_unrelated_query():
    assert KeywordRetriever(docs=FAQ_DOCS).invoke("zebra") == []


def test_rag_chain_returns_answer_and_sources():
    model = FakeListChatModel(responses=["Five business days [billing.md#refunds]."])
    retriever = make_store().as_retriever(search_kwargs={"k": 1})
    out = rag_chain(model, retriever).invoke({"question": "How long do refunds take?"})
    assert out["answer"].startswith("Five business days")
    assert [d.metadata["source"] for d in out["docs"]] == ["billing.md"]


def test_context_is_tagged_with_source_and_section():
    assert format_docs(FAQ_DOCS[:1]).startswith("[billing.md#refunds] Refunds")
