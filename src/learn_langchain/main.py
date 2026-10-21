"""
The Learning Hub - LangChain LCEL & Autonomous Agent Orchestrator CLI.
Demonstrates Runnable composition, RAG vector retrieval, and ReAct agent loops.
"""

from __future__ import annotations
import sys
from .roadmap import LANGCHAIN_STAGES, get_completed_count, get_progress_percentage
from .lcel import (
    PromptTemplate,
    MockChatModel,
    StrOutputParser,
    RunnableParallel,
    Document,
    SimpleTextSplitter,
    VectorRetriever,
    Tool,
    AgentExecutor
)


def print_banner() -> None:
    print("=" * 72)
    print("  THE LEARNING HUB: LANGCHAIN MULTI-MODEL AGENT ORCHESTRATION ENGINE  ")
    print("=" * 72)


def display_roadmap() -> None:
    print("\n[+] 7-Stage LangChain Pedagogical Mastery Roadmap:")
    for stage in LANGCHAIN_STAGES:
        status = "[DONE]" if stage["completed"] else "[TODO]"
        print(f"  {status} Stage {stage['stage_number']}: {stage['title']}")
        print(f"         Focus: {stage['domain_focus']}")
    print(f"\nProgress: {get_completed_count()}/{len(LANGCHAIN_STAGES)} Stages Complete ({get_progress_percentage()}%)\n")


def demonstrate_lcel_chain() -> None:
    print("-" * 60)
    print("1. LCEL Pipe Operator Composition (Prompt | Model | Parser)")
    print("-" * 60)

    prompt = PromptTemplate.from_template("Explain the architectural benefits of {technology} in enterprise AI.")
    model = MockChatModel(
        model_name="claude-3-5-sonnet",
        responses={
            "enterprise AI": "Enterprise AI requires high reliability, LCEL declarative composition, and strict observability."
        }
    )
    parser = StrOutputParser()

    chain = prompt | model | parser
    result = chain.invoke({"technology": "LangChain Expression Language (LCEL)"})
    print(f"  [Input]  technology='LangChain Expression Language (LCEL)'")
    print(f"  [Chain]  PromptTemplate | MockChatModel | StrOutputParser")
    print(f"  [Output] {result}\n")


def demonstrate_parallel_rag() -> None:
    print("-" * 60)
    print("2. RunnableParallel & In-Memory Vector Retrieval (RAG)")
    print("-" * 60)

    # Populate vector store with documents
    docs = [
        Document("LCEL provides first-class streaming support with minimal latency overhead.", {"source": "lcel_docs"}),
        Document("LangGraph adds cyclical graph state machines for long-running autonomous agents.", {"source": "langgraph_docs"}),
        Document("Vector databases like Chroma, Pinecone, and FAISS index high-dimensional embeddings.", {"source": "vector_docs"}),
    ]
    retriever = VectorRetriever(k=2)
    retriever.add_documents(docs)

    prompt = PromptTemplate.from_template("Context:\n{context}\n\nQuestion: {question}\nAnswer based on context:")
    model = MockChatModel(model_name="gpt-4o")
    parser = StrOutputParser()

    # RunnableParallel prepares context retrieval alongside question passthrough
    rag_chain = (
        RunnableParallel({
            "context": retriever,
            "question": lambda x: x
        })
        | prompt
        | model
        | parser
    )

    query = "How do vector databases index embeddings?"
    result = rag_chain.invoke(query)
    print(f"  [Query]  '{query}'")
    print(f"  [Output] {result}\n")


def demonstrate_react_agent() -> None:
    print("-" * 60)
    print("3. Autonomous ReAct Agent Loop (Thought -> Action -> Observation)")
    print("-" * 60)

    def calc(expr: str) -> str:
        # safe evaluation of simple arithmetic
        try:
            allowed = set("0123456789+-*/. ()")
            if all(c in allowed for c in expr):
                return str(eval(expr))
            return "Unsafe characters in expression"
        except Exception as e:
            return f"Math error: {e}"

    tools = [
        Tool("calculator", calc, "Useful for evaluating math calculations and expressions."),
        Tool("search", lambda q: f"Search Knowledge Base: {q} is supported natively in LangChain v0.3.", "Search internal knowledge base.")
    ]

    agent = AgentExecutor(tools=tools, max_iterations=5)
    
    # Run arithmetic task
    res1 = agent.run("Calculate 125 * 8 for the token budget.")
    print(f"  [User Task 1] '{res1['input']}'")
    for step in res1["steps"]:
        print(f"    Thought:     {step.thought}")
        print(f"    Action:      {step.action}({step.action_input})")
        print(f"    Observation: {step.observation}")
    print(f"    Final:       {res1['output']}\n")

    # Run search task
    res2 = agent.run("Find information about LangChain v0.3 features")
    print(f"  [User Task 2] '{res2['input']}'")
    for step in res2["steps"]:
        print(f"    Thought:     {step.thought}")
        print(f"    Action:      {step.action}({step.action_input})")
        print(f"    Observation: {step.observation}")
    print(f"    Final:       {res2['output']}\n")


def main() -> None:
    print_banner()
    display_roadmap()
    demonstrate_lcel_chain()
    demonstrate_parallel_rag()
    demonstrate_react_agent()
    print("=" * 72)
    print("  LANGCHAIN PRODUCTION ENGINE RUN COMPLETED SUCCESSFULLY  ")
    print("=" * 72)


if __name__ == "__main__":
    main()
