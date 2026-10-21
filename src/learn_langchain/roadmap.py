"""
The Learning Hub - LangChain Multi-Model Agent Orchestration Roadmap
"""

from typing import List, Dict, Any

LANGCHAIN_STAGES: List[Dict[str, Any]] = [
    {
        "stage_number": 1,
        "title": "Foundations & The LangChain Expression Language (LCEL)",
        "domain_focus": "Runnable protocol, pipe operator composition (A | B), batching, async execution, streaming",
        "completed": True,
        "key_topics": ["RunnableSequence & RunnableParallel", "PromptTemplate interpolation", "StrOutputParser", "Fallback & Retry policies"]
    },
    {
        "stage_number": 2,
        "title": "Document Loaders, Text Splitters & Vector Embeddings",
        "domain_focus": "RecursiveCharacterTextSplitter, PDF/HTML loaders, dense embeddings, vector indexing",
        "completed": True,
        "key_topics": ["Chunk Size & Chunk Overlap", "Dense vs Sparse Embeddings", "Metadata preservation", "Token-aware splitters"]
    },
    {
        "stage_number": 3,
        "title": "Vector Stores & Advanced Retrieval Strategies (RAG)",
        "domain_focus": "Chroma, Pinecone, FAISS, ParentDocumentRetriever, MultiQueryRetriever, Self-Querying, HyDE",
        "completed": True,
        "key_topics": ["Cosine Similarity & Maximal Marginal Relevance (MMR)", "Context Compression", "Ensemble Retrievers", "Hypothetical Document Embeddings (HyDE)"]
    },
    {
        "stage_number": 4,
        "title": "Memory Systems & Multi-Turn State Management",
        "domain_focus": "ChatMessageHistory, ConversationBufferMemory, ConversationSummaryMemory, Redis session stores",
        "completed": True,
        "key_topics": ["Windowed Buffer Memory", "LLM-driven Memory Summarization", "External Key-Value Sessions", "Ephemeral Scratchpads"]
    },
    {
        "stage_number": 5,
        "title": "Tool Calling, Custom Tools & Structured Outputs",
        "domain_focus": "@tool decorator, Pydantic schema validation, OpenAI/Anthropic native function calling, structured extraction",
        "completed": True,
        "key_topics": ["Pydantic v2 Tool Signatures", "Dynamic Tool Binding (.bind_tools)", "Error Recovery & Schema Retries", "Multi-modal Tool Execution"]
    },
    {
        "stage_number": 6,
        "title": "Autonomous Agents & ReAct Decision Loops",
        "domain_focus": "create_react_agent, ToolCallingAgent, Plan-and-Solve, LangGraph stateful graph migration",
        "completed": True,
        "key_topics": ["Thought-Action-Observation Loop", "AgentExecutor Max Iterations & Timeout", "Human-in-the-Loop Interrupts", "LangGraph StateGraph"]
    },
    {
        "stage_number": 7,
        "title": "Staff AI Systems Architect Interview Handbook",
        "domain_focus": "40+ staff scenario Q&As, LangSmith distributed tracing, RAG hallucination guardrails, token cost optimization",
        "completed": True,
        "key_topics": ["LangSmith Tracing & Evaluators", "RAG Triad (Context Relevance, Groundedness, Answer Relevance)", "Semantic Cache (GPTCache)", "Production Hardening"]
    }
]

def get_completed_count() -> int:
    return sum(1 for s in LANGCHAIN_STAGES if s["completed"])

def get_progress_percentage() -> int:
    return round((get_completed_count() / len(LANGCHAIN_STAGES)) * 100)
