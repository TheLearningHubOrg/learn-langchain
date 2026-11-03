# Learn LangChain 🦜

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![LangChain Version](https://img.shields.io/badge/LangChain-1.4+-1C3C3C.svg?logo=langchain)](https://docs.langchain.com/oss/python/langchain/overview)
[![CI](https://github.com/TheLearningHubOrg/learn-langchain/actions/workflows/ci.yml/badge.svg)](https://github.com/TheLearningHubOrg/learn-langchain/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/TheLearningHubOrg/learn-langchain)](https://github.com/TheLearningHubOrg/learn-langchain/releases)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LCEL](https://img.shields.io/badge/LCEL-Runnables-purple.svg)](https://docs.langchain.com/oss/python/langchain/overview)

**From your first chat-model call to staff-level LangChain engineering: models, LCEL chains, agents, retrieval and production operations.**  
Covers chat models and messages, prompt templates, LCEL composition, output parsing and structured output, the Runnable protocol, streaming, tools, `create_agent` with middleware, document loaders, vector retrievers, memory, and LangSmith observability.

[Getting Started](#1-stage-1-foundations-packages-chat-models--messages) • [Prompts & LCEL](#2-stage-2-prompts-lcel-composition--output-parsing) • [Runnables](#3-stage-3-the-runnable-protocol-streaming-config--resilience) • [Agents](#4-stage-4-tools-agents--middleware) • [Retrieval](#5-stage-5-retrieval-rag--memory) • [Production](#6-stage-6-production-observability-testing--deployment) • [Interview Prep](#7-stage-7-staff-langchain-engineer-interview-handbook--cheatsheet)

<br/>

<a href="https://www.buymeacoffee.com/manthanank">
  <img src="public/bmc-button.svg" alt="Buy Me A Coffee" width="180">
</a>

</div>

> **Language choice.** Every example, the starter project and its tests are written in **Python**. LangChain ships for Python and for JavaScript/TypeScript, but the Python package is the reference implementation: new integrations, middleware and documentation land there first, and most of the ecosystem (LangGraph, LangSmith SDK, evaluation tooling, vector-store clients) is Python-first. The concepts transfer to `@langchain/core` almost one to one.

---

## 🗺️ 7-Stage Pedagogical Roadmap

```mermaid
flowchart LR
    S1["Stage 1: Models & Messages"] --> S2["Stage 2: Prompts, LCEL & Parsers"]
    S2 --> S3["Stage 3: Runnable Protocol"]
    S3 --> S4["Stage 4: Tools & Agents"]
    S4 --> S5["Stage 5: Retrieval & Memory"]
    S5 --> S6["Stage 6: Production"]
    S6 --> M["Masterclasses M1-M5"]
    M --> S7["Stage 7: Staff Interview Handbook"]
```

| Stage | Focus Domain | Core Concepts & Engineering Outcomes |
| :--- | :--- | :--- |
| **Stage 1** | **Foundations: Packages, Chat Models & Messages** | `langchain` vs `langchain-core` vs partner packages, `init_chat_model("provider:model")`, `SystemMessage`/`HumanMessage`/`AIMessage`, `content_blocks`, `usage_metadata`, `invoke`/`stream`/`batch` and their async twins. Outcome: run the starter service and swap providers with one environment variable. |
| **Stage 2** | **Prompts, LCEL Composition & Output Parsing** | `ChatPromptTemplate`, `MessagesPlaceholder`, `.partial()`, the `\|` operator and `RunnableSequence`, `StrOutputParser`, `JsonOutputParser`, `PydanticOutputParser`, `with_structured_output`. Outcome: a typed classification chain that rejects malformed model output. |
| **Stage 3** | **The Runnable Protocol: Streaming, Config & Resilience** | `RunnableParallel`, `RunnablePassthrough.assign`, `RunnableLambda`, `RunnableBranch`, `RunnableConfig` (tags, metadata, callbacks, `max_concurrency`), `astream_events`, `with_retry`, `with_fallbacks`, custom `BaseChatModel`. Outcome: a streaming, retrying, parallel triage pipeline behind FastAPI. |
| **Stage 4** | **Tools, Agents & Middleware** | `@tool`, `bind_tools`, `ToolMessage`, the tool-calling loop, `create_agent`, built-in middleware (`SummarizationMiddleware`, `HumanInTheLoopMiddleware`, `ModelCallLimitMiddleware`), `response_format`. Outcome: a bounded agent that calls your own functions. |
| **Stage 5** | **Retrieval, RAG & Memory** | `Document`, loaders, `RecursiveCharacterTextSplitter`, embeddings, `InMemoryVectorStore` and production stores, `as_retriever()`, RAG chains with citations, conversation memory with LangGraph checkpointers, `trim_messages`. Outcome: a grounded Q&A service over your own documents. |
| **Stage 6** | **Production: Observability, Testing & Deployment** | LangSmith tracing (`LANGSMITH_TRACING`), fake models in unit tests, evaluation datasets, caching, `InMemoryRateLimiter`, timeouts, prompt-injection defences, containerised serving. Outcome: a traced, tested service with CI and a non-root Docker image. |
| **Masterclasses** | **Middleware internals, streaming, structured output, migration, flagship blueprint** | How `create_agent` compiles to a LangGraph state graph, token streaming across HTTP, schema-first extraction at scale, moving 0.x code to 1.x and `langchain-classic`, and an end-to-end support-triage platform. |
| **Stage 7** | **Staff Interview Handbook** | 40+ interview Q&As across concepts, internals, architecture and debugging scenarios, plus a one-page cheatsheet. |

---

## 🆕 LangChain Versions, What's New & Migration

LangChain is a family of packages that version together but not in lockstep. `langchain-core` holds the abstractions (messages, Runnables, prompts, parsers, tools). `langchain` holds the high-level entry points (`create_agent`, `init_chat_model`, middleware). Partner packages such as `langchain-openai` or `langchain-anthropic` hold one provider each. This guide targets **langchain 1.4 / langchain-core 1.7** (current stable in November 2026).

### V.1 Release Timeline

```mermaid
timeline
    title LangChain releases that matter for this guide
    section 0.1 (Jan 2024)
      Package split : langchain-core and langchain-community separated from langchain
    section 0.2 (May 2024)
      Partner packages : langchain no longer depends on langchain-community
      astream_events v2 : one event stream for every step of a chain
    section 0.3 (Sep 2024)
      Pydantic 2 internally : Python 3.8 dropped
    section 1.0 (Oct 2025)
      create_agent and middleware : legacy chains moved to langchain-classic
      Standard content blocks : Python 3.10 minimum
    section 1.1 to 1.4 (Nov 2025 to Sep 2026)
      Model profiles : more built-in middleware, current stable line
```

### V.2 Compatibility Matrix

| langchain | Released | langchain-core | Python | Pydantic | LangGraph | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.4.x | Sep 2026 | 1.7.x | 3.10+ | 2.x | 1.2.x | Current stable, used by this guide |
| 1.0.x | Oct 2025 | 1.0.x | 3.10+ | 2.x | 1.0.x | Superseded by 1.x minors (no breaking changes inside 1.x) |
| 0.3.x | Sep 2024 | 0.3.x | 3.9+ | 2.x | 0.2-0.6 | Maintenance only; plan the move to 1.x |
| 0.2.x | May 2024 | 0.2.x | 3.8+ | 1.x or 2.x | 0.0.x-0.2 | End of life |
| 0.1.x | Jan 2024 | 0.1.x | 3.8+ | 1.x | n/a | End of life |

Partner packages declare their own `langchain-core` range. When `pip` reports a conflict, upgrade `langchain-core` first and the partner package second; the core package is the one everything else pins against.

### V.3 What's New in 1.x

#### `create_agent` replaces `AgentExecutor`

The 0.x agent stack needed a prompt with an `agent_scratchpad` slot, an agent constructor and an executor loop. In 1.x one function builds a LangGraph state graph that runs the model-tool loop for you.

```python
# Before (0.3): three objects and a scratchpad prompt
from langchain.agents import AgentExecutor, create_tool_calling_agent

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, max_iterations=5)
executor.invoke({"input": "What is the status of order 42?"})
```

```python
# After (1.x): one call, messages in and messages out
from langchain.agents import create_agent
from langchain.tools import tool


@tool
def order_status(order_id: int) -> str:
    """Look up the shipping status of an order."""
    return "shipped" if order_id % 2 == 0 else "processing"


agent = create_agent("openai:gpt-5-mini", tools=[order_status], system_prompt="You are a support agent.")
result = agent.invoke({"messages": [{"role": "user", "content": "What is the status of order 42?"}]})
print(result["messages"][-1].content)
```

#### Middleware

Cross-cutting behaviour (summarising long histories, human approval, call limits, PII redaction, retries) is now a list of middleware objects instead of subclassed executors.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, SummarizationMiddleware

agent = create_agent(
    "openai:gpt-5-mini",
    tools=[order_status],
    middleware=[
        SummarizationMiddleware(model="openai:gpt-5-nano", trigger=("tokens", 6000), keep=("messages", 20)),
        ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),
    ],
)
```

#### Standard content blocks and the `.text` property

Providers return different shapes for reasoning, citations and tool calls. `message.content_blocks` normalises them into typed dicts (`{"type": "text", ...}`, `{"type": "reasoning", ...}`, `{"type": "tool_call", ...}`). `message.text` is now a **property** that joins the text blocks.

```python
# Before (0.3)
text = reply.content if isinstance(reply.content, str) else reply.text()

# After (1.x)
text = reply.text
for block in reply.content_blocks:
    if block["type"] == "reasoning":
        print("model reasoning:", block.get("reasoning"))
```

#### Legacy chains moved to `langchain-classic`

`LLMChain`, `ConversationChain`, `RetrievalQA`, `ConversationalRetrievalChain`, `AgentExecutor` and the old memory classes left the `langchain` package. They live on, unchanged, in `langchain-classic`.

```python
# Before (0.3)
from langchain.chains import RetrievalQA

# After (1.x), as a stop-gap while you migrate to LCEL or create_agent
from langchain_classic.chains import RetrievalQA
```

#### Model profiles

Chat models expose a `profile` describing what the model supports (context window, tool calling, structured output, modalities) when the provider integration knows it. Middleware such as summarisation uses it to choose thresholds, and you can use it to route requests.

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("openai:gpt-5-mini")
profile = model.profile or {}
print(profile.get("max_input_tokens"), profile.get("tool_calling"))
```

### V.4 Migration Guide (0.3 → 1.x)

```bash
# 1. Python 3.10 or newer is required by every 1.x package.
python --version

# 2. Upgrade core first, then langchain, then each partner package you use.
pip install -U "langchain-core>=1.7,<2" "langchain>=1.4,<2"
pip install -U langchain-openai langchain-anthropic   # whichever providers you use

# 3. Keep legacy chains running while you port them.
pip install -U langchain-classic

# 4. Find the imports that moved.
grep -rnE "from langchain\.(chains|memory|retrievers|hub|indexes|text_splitter)|AgentExecutor|LLMChain" --include=*.py .

# 5. Find .text() calls that should become the .text property.
grep -rnE "\.text\(\)" --include=*.py .
```

Port in this order: imports that moved to `langchain-classic` (mechanical), `.text()` to `.text` (mechanical), legacy chains to LCEL (Stage 2), `AgentExecutor` to `create_agent` (Stage 4), old memory classes to a LangGraph checkpointer (Stage 5). [Masterclass M4](#m4-masterclass-migrating-0x-code-to-langchain-1x) walks through a full migration.

### V.5 Deprecations & Breaking Changes

| Version | Deprecated / removed | Replacement | What breaks and how to fix it |
| --- | --- | --- | --- |
| 1.0 | `AgentExecutor`, `create_react_agent` (LangGraph prebuilt) | `langchain.agents.create_agent` | Input becomes `{"messages": [...]}` and output is the final state; read `result["messages"][-1]`. |
| 1.0 | `LLMChain`, `ConversationChain`, `RetrievalQA`, `load_qa_chain` | LCEL: `prompt \| model \| parser` | `ImportError` from `langchain.chains`; install `langchain-classic` as a bridge, then rewrite. |
| 1.0 | `ConversationBufferMemory` and the other memory classes | LangGraph checkpointer (`InMemorySaver`, Postgres saver) with a `thread_id` | Memory is now state keyed by thread, not an object attached to a chain. |
| 1.0 | `BaseMessage.text()` method | `BaseMessage.text` property | Calling `.text()` emits a deprecation warning; drop the parentheses. |
| 1.0 | Python 3.9 | Python 3.10+ | `pip` refuses to install 1.x on 3.9. |
| 0.3 | `langchain_core.pydantic_v1` shim | Import from `pydantic` directly | Models built on the shim fail validation in 1.x. |
| 0.2 | `astream_events(version="v1")` | `version="v2"` (the default) | Event names and nesting differ; v2 adds `parent_ids`. |
| 0.2 | Provider classes in `langchain_community.chat_models` (OpenAI, Anthropic, ...) | Partner packages (`langchain_openai.ChatOpenAI`, ...) | The community copies receive no fixes; switch imports. |

---

## 📋 Table of Contents

- [🆕 LangChain Versions, What's New & Migration](#-langchain-versions-whats-new--migration)
- [1. Stage 1: Foundations: Packages, Chat Models & Messages](#1-stage-1-foundations-packages-chat-models--messages)
  - [1.1 What LangChain Is and the Problem It Solves](#11-what-langchain-is-and-the-problem-it-solves)
  - [1.2 The Package Map](#12-the-package-map)
  - [1.3 Installation & First Run](#13-installation--first-run)
  - [1.4 Line-by-Line Breakdown of the Starter Project](#14-line-by-line-breakdown-of-the-starter-project)
  - [1.5 Choosing a Model with `init_chat_model`](#15-choosing-a-model-with-init_chat_model)
  - [1.6 Messages: the Universal Currency](#16-messages-the-universal-currency)
  - [1.7 Calling a Model: `invoke`, `stream`, `batch` and Async](#17-calling-a-model-invoke-stream-batch-and-async)
  - [1.8 Model Parameters, Tokens and Usage Metadata](#18-model-parameters-tokens-and-usage-metadata)
  - [1.9 The Offline Model Behind the Starter](#19-the-offline-model-behind-the-starter)
  - [1.10 Pitfalls](#110-pitfalls)
  - [1.11 Best Practices](#111-best-practices)
  - [1.12 Hands-on Exercise](#112-hands-on-exercise)
- [2. Stage 2: Prompts, LCEL Composition & Output Parsing](#2-stage-2-prompts-lcel-composition--output-parsing)
  - [2.1 Prompt Templates](#21-prompt-templates)
  - [2.2 `MessagesPlaceholder` and Few-Shot Prompts](#22-messagesplaceholder-and-few-shot-prompts)
  - [2.3 Partial Variables and Prompt Composition](#23-partial-variables-and-prompt-composition)
  - [2.4 LCEL: the Pipe Operator and `RunnableSequence`](#24-lcel-the-pipe-operator-and-runnablesequence)
  - [2.5 Output Parsers](#25-output-parsers)
  - [2.6 Structured Output with `with_structured_output`](#26-structured-output-with-with_structured_output)
  - [2.7 Line-by-Line: the Starter's Classification Chain](#27-line-by-line-the-starters-classification-chain)
  - [2.8 Replacing `LLMChain` and Other Legacy Chains](#28-replacing-llmchain-and-other-legacy-chains)
  - [2.9 Pitfalls](#29-pitfalls)
  - [2.10 Best Practices](#210-best-practices)
  - [2.11 Hands-on Exercise](#211-hands-on-exercise)
- [3. Stage 3: The Runnable Protocol: Streaming, Config & Resilience](#3-stage-3-the-runnable-protocol-streaming-config--resilience)
  - [3.1 The Runnable Interface](#31-the-runnable-interface)
  - [3.2 `RunnableParallel`: Fan Out and Merge](#32-runnableparallel-fan-out-and-merge)
  - [3.3 `RunnablePassthrough`, `.assign()` and `.pick()`](#33-runnablepassthrough-assign-and-pick)
  - [3.4 `RunnableLambda` and Custom Steps](#34-runnablelambda-and-custom-steps)
  - [3.5 Routing: `RunnableBranch` vs a Routing Function](#35-routing-runnablebranch-vs-a-routing-function)
  - [3.6 `RunnableConfig`: Tags, Metadata, Callbacks, Concurrency and Configurable Fields](#36-runnableconfig-tags-metadata-callbacks-concurrency-and-configurable-fields)
  - [3.7 Streaming: `stream`, `astream_events` and the Event Model](#37-streaming-stream-astream_events-and-the-event-model)
  - [3.8 Writing a Custom Chat Model](#38-writing-a-custom-chat-model)
  - [3.9 Resilience: `with_retry`, `with_fallbacks` and Timeouts](#39-resilience-with_retry-with_fallbacks-and-timeouts)
  - [3.10 Batching and Concurrency Control](#310-batching-and-concurrency-control)
  - [3.11 Pitfalls](#311-pitfalls)
  - [3.12 Best Practices](#312-best-practices)
  - [3.13 Hands-on Exercise](#313-hands-on-exercise)
- [4. Stage 4: Tools, Agents & Middleware](#4-stage-4-tools-agents--middleware)
  - [4.1 Defining Tools with `@tool`](#41-defining-tools-with-tool)
  - [4.2 The Tool-Calling Loop by Hand](#42-the-tool-calling-loop-by-hand)
  - [4.3 `create_agent`](#43-create_agent)
  - [4.4 Middleware](#44-middleware)
  - [4.5 Pitfalls](#45-pitfalls)
  - [4.6 Best Practices](#46-best-practices)
  - [4.7 Hands-on Exercise](#47-hands-on-exercise)
- [5. Stage 5: Retrieval, RAG & Memory](#5-stage-5-retrieval-rag--memory)
  - [5.1 Documents, Splitters and Embeddings](#51-documents-splitters-and-embeddings)
  - [5.2 A Cited RAG Chain](#52-a-cited-rag-chain)
  - [5.3 Conversation Memory with a Checkpointer](#53-conversation-memory-with-a-checkpointer)
  - [5.4 Pitfalls](#54-pitfalls)
  - [5.5 Best Practices](#55-best-practices)
  - [5.6 Hands-on Exercise](#56-hands-on-exercise)
- [6. Stage 6: Production: Observability, Testing & Deployment](#6-stage-6-production-observability-testing--deployment)
  - [6.1 Tracing with LangSmith](#61-tracing-with-langsmith)
  - [6.2 Testing Without the Network](#62-testing-without-the-network)
  - [6.3 Caching, Rate Limiting and Timeouts](#63-caching-rate-limiting-and-timeouts)
  - [6.4 Serving](#64-serving)
  - [6.5 Pitfalls](#65-pitfalls)
  - [6.6 Best Practices](#66-best-practices)
  - [6.7 Hands-on Exercise](#67-hands-on-exercise)
- [M1. Masterclass: Agent Middleware Internals](#m1-masterclass-agent-middleware-internals)
  - [M1.1 How the Agent Graph Is Built](#m11-how-the-agent-graph-is-built)
  - [M1.2 Worked Example: a Budget Middleware](#m12-worked-example-a-budget-middleware)
  - [M1.3 Trade-offs: Middleware vs Custom LangGraph](#m13-trade-offs-middleware-vs-custom-langgraph)
  - [M1.4 Production Checklist](#m14-production-checklist)
- [M2. Masterclass: Streaming Architecture End to End](#m2-masterclass-streaming-architecture-end-to-end)
  - [M2.1 Where Buffering Hides](#m21-where-buffering-hides)
  - [M2.2 Worked Example](#m22-worked-example)
  - [M2.3 Trade-offs](#m23-trade-offs)
  - [M2.4 Production Checklist](#m24-production-checklist)
- [M3. Masterclass: Structured Output at Scale](#m3-masterclass-structured-output-at-scale)
  - [M3.1 How Providers Enforce Schemas](#m31-how-providers-enforce-schemas)
  - [M3.2 Worked Example](#m32-worked-example)
  - [M3.3 Trade-offs](#m33-trade-offs)
  - [M3.4 Production Checklist](#m34-production-checklist)
- [M4. Masterclass: Migrating 0.x Code to LangChain 1.x](#m4-masterclass-migrating-0x-code-to-langchain-1x)
  - [M4.1 How the Migration Proceeds](#m41-how-the-migration-proceeds)
  - [M4.2 Worked Example](#m42-worked-example)
  - [M4.3 Trade-offs](#m43-trade-offs)
  - [M4.4 Production Checklist](#m44-production-checklist)
- [M5. Masterclass: Flagship Blueprint: Support Triage Platform](#m5-masterclass-flagship-blueprint-support-triage-platform)
  - [M5.1 Architecture](#m51-architecture)
  - [M5.2 Build Plan](#m52-build-plan)
  - [M5.3 Trade-offs](#m53-trade-offs)
  - [M5.4 Production Checklist](#m54-production-checklist)
- [7. Stage 7: Staff LangChain Engineer Interview Handbook & Cheatsheet](#7-stage-7-staff-langchain-engineer-interview-handbook--cheatsheet)
  - [7.1 Core Concepts (Q1-Q10)](#71-core-concepts-q1-q10)
  - [7.2 Internals & Performance (Q11)](#72-internals--performance-q11)
  - [7.3 Architecture & Design (Q12)](#73-architecture--design-q12)
  - [7.4 Scenario & Debugging Questions (Q13)](#74-scenario--debugging-questions-q13)
  - [7.5 Staff Cheatsheet](#75-staff-cheatsheet)
- [🧪 Example Projects](#-example-projects)
- [📝 Cheat Sheets](#-cheat-sheets)
- [📚 Resources](#-resources)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)
- [🙏 Acknowledgments](#-acknowledgments)
- [🌐 Connect with me](#-connect-with-me)
- [☕ Support](#-support)

---

## 1. Stage 1: Foundations: Packages, Chat Models & Messages

This stage explains what LangChain adds on top of a raw provider SDK, how its packages fit together, and how to call any chat model through one interface. You need Python 3.12+ and basic `pip`/virtualenv skills; no API key is required because the starter ships an offline model. At the end you can run the starter service, call it over HTTP, and point it at OpenAI, Anthropic, Google or a local Ollama model by changing one environment variable.

```mermaid
flowchart TD
    APP["Your code"] --> LC["langchain: create_agent, init_chat_model, middleware"]
    APP --> CORE["langchain-core: messages, Runnables, prompts, parsers, tools"]
    LC --> CORE
    LC --> LG["langgraph: state graph runtime for agents"]
    CORE --> P1["langchain-openai"]
    CORE --> P2["langchain-anthropic"]
    CORE --> P3["langchain-ollama / others"]
    P1 --> API1["Provider HTTP API"]
    P2 --> API2["Provider HTTP API"]
    P3 --> API3["Local or hosted model"]
    CORE -.traces.-> LS["LangSmith"]
```

### 1.1 What LangChain Is and the Problem It Solves

Every model provider has its own SDK, its own message format, its own way to declare tools, stream tokens and report usage. Code written against one SDK is hard to move to another, and the glue around the call (prompt formatting, parsing, retries, tracing, fallbacks) gets rewritten in every project. LangChain standardises three things:

1. **A common model interface.** `BaseChatModel` gives every provider the same `invoke`, `stream`, `batch`, `bind_tools` and `with_structured_output` methods, and the same `AIMessage` result with normalised `tool_calls`, `usage_metadata` and `content_blocks`.
2. **A composition protocol.** Everything (prompts, models, parsers, retrievers, your own functions) is a `Runnable`. Runnables compose with `|` into pipelines that automatically get sync, async, streaming, batching, tracing and retry support. This is LCEL, the LangChain Expression Language.
3. **An agent runtime.** `create_agent` builds a tool-calling loop on top of LangGraph, with middleware hooks for the parts every real agent needs (limits, approval, summarisation, redaction).

| Approach | Good at | Weak at | Pick it when |
| --- | --- | --- | --- |
| Raw provider SDK (`openai`, `anthropic`) | Zero abstraction, newest provider features on day one | Provider lock-in, you hand-write retries, parsing, tracing and fallbacks | One provider, one or two calls, no orchestration |
| LangChain (`langchain-core` + `langchain`) | Provider-neutral models, LCEL pipelines, tools, agents, integrations, tracing | One more dependency layer; abstractions can hide provider-specific options | Several steps, several providers, or you want agents and RAG without writing the plumbing |
| LangGraph directly | Explicit state machines, cycles, persistence, human-in-the-loop, durable execution | More code for simple chains | Long-running or branching workflows where you need control over every edge |
| Other frameworks (LlamaIndex, CrewAI, AutoGen) | Strong opinions for one style (data indexing, role-playing crews, conversational agents) | Smaller integration surface or a different composition model | Their opinion matches your problem better than LCEL does |

LangChain and LangGraph are not competitors: `create_agent` returns a compiled LangGraph graph, and a LangGraph node can call any LCEL chain.

### 1.2 The Package Map

LangChain is split so that you install only what you use. Getting the split wrong is the most common source of `ImportError` and version conflicts.

| Package | Contains | Install when |
| --- | --- | --- |
| `langchain-core` | `BaseChatModel`, messages, `Runnable` and LCEL, prompts, output parsers, tools, `Document`, vector store and retriever interfaces, callbacks, in-memory test doubles | Always (every other package depends on it) |
| `langchain` | `init_chat_model`, `create_agent`, agent middleware, `langchain.messages` / `langchain.tools` re-exports | You use agents or provider strings |
| `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`, `langchain-ollama`, ... | One provider's chat model, embeddings and provider tools | You call that provider |
| `langchain-community` | Community-maintained integrations (loaders, smaller vector stores, niche providers) | You need an integration with no partner package |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter`, Markdown and code splitters | You chunk documents (Stage 5) |
| `langchain-classic` | Pre-1.0 chains, `AgentExecutor`, legacy memory | You are migrating old code (M4) |
| `langgraph` | State graph runtime, checkpointers, interrupts | Installed with `langchain`; use directly for custom workflows |
| `langsmith` | Tracing, datasets, evaluation client | Installed with `langchain-core`; enable with environment variables (Stage 6) |

```mermaid
flowchart LR
    subgraph AB["Abstractions"]
        CORE["langchain-core"]
    end
    subgraph EP["Entry points"]
        LC["langchain"]
        LG["langgraph"]
        CL["langchain-classic"]
    end
    subgraph IN["Integrations"]
        OAI["langchain-openai"]
        ANT["langchain-anthropic"]
        COM["langchain-community"]
        TS["langchain-text-splitters"]
    end
    LC --> CORE
    LC --> LG
    CL --> CORE
    OAI --> CORE
    ANT --> CORE
    COM --> CORE
    TS --> CORE
```

The arrows show the dependency rule that keeps upgrades sane: integrations depend only on `langchain-core`, never on `langchain`. That is why `langchain-core` must be upgraded first and why a library you publish should depend on `langchain-core` alone.

### 1.3 Installation & First Run

```bash
git clone https://github.com/TheLearningHubOrg/learn-langchain.git
cd learn-langchain

python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt  # langchain, langchain-core, fastapi, uvicorn, pytest, httpx, ruff
pytest -q                            # 29 tests, all offline

uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```bash
curl -s localhost:8000/health
# {"status":"ok"}

curl -s -X POST localhost:8000/triage \
  -H 'content-type: application/json' \
  -d '{"text": "Urgent: I was charged twice for invoice 1043. Please refund."}'
# {"text":"Urgent: I was charged twice for invoice 1043. Please refund.",
#  "summary":"Urgent: I was charged twice for invoice 1043.",
#  "label":{"category":"billing","urgency":"high"}}

curl -sN -X POST localhost:8000/summarize/stream \
  -H 'content-type: application/json' \
  -d '{"text": "The export button does nothing. I tried two browsers."}'
# The export button does nothing.      (arrives word by word)
```

To use a hosted model, install its partner package, export its key and set `LC_MODEL`. Nothing in `app/` changes:

```bash
pip install langchain-openai
export OPENAI_API_KEY=sk-...
LC_MODEL=openai:gpt-5-mini uvicorn app.main:app --port 8000

# or Anthropic, with OpenAI as the fallback when Anthropic errors
pip install langchain-anthropic
export ANTHROPIC_API_KEY=...
LC_MODEL=anthropic:claude-sonnet-4-5 LC_FALLBACK_MODEL=openai:gpt-5-mini uvicorn app.main:app --port 8000

# or a local model through Ollama
pip install langchain-ollama
LC_MODEL=ollama:llama3.2 uvicorn app.main:app --port 8000
```

Model identifiers change faster than this guide. Any model id your provider currently lists works in the `provider:model` string.

### 1.4 Line-by-Line Breakdown of the Starter Project

```text
learn-langchain/
├── app/
│   ├── config.py        Settings from LC_* environment variables
│   ├── rules_model.py   RulesChatModel: an offline BaseChatModel subclass
│   ├── models.py        build_chat_model() and build_guarded_model() (retry + fallback)
│   ├── chains.py        prompts, parsers and the LCEL chains
│   ├── schemas.py       Pydantic request/response bodies
│   └── main.py          FastAPI routes: /health, /info, /summarize, /summarize/stream, /triage, /triage/batch
├── examples/            01_models_and_messages.py, 02_prompts_and_parsers.py, 03_runnables.py
└── tests/               pytest suite; also runs every example script
```

The model factory in `app/models.py` is the only place that knows which provider is in use:

```python
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.config import Settings
from app.rules_model import RulesChatModel


def build_chat_model(spec: str, temperature: float = 0.0) -> BaseChatModel:
    if spec in ("", "rules"):
        return RulesChatModel()
    from langchain.chat_models import init_chat_model

    return init_chat_model(spec, temperature=temperature)


def build_guarded_model(settings: Settings) -> Runnable:
    primary = build_chat_model(settings.model, settings.temperature)
    guarded: Runnable = primary.with_retry(stop_after_attempt=2, wait_exponential_jitter=True)
    if settings.fallback_model:
        backup = build_chat_model(settings.fallback_model, settings.temperature)
        guarded = guarded.with_fallbacks([backup])
    return guarded.with_config(run_name="guarded_model")
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `RulesChatModel()` | Offline default | A `BaseChatModel` subclass with keyword rules; it supports every Runnable method, so tests exercise the real LangChain machinery. |
| `from langchain.chat_models import init_chat_model` (inside the function) | Lazy import | `langchain` and the provider package load only when a real provider is requested, which keeps test start-up fast. |
| `init_chat_model(spec, temperature=...)` | Provider factory | Splits `"openai:gpt-5-mini"` into provider and model, imports `langchain_openai.ChatOpenAI`, and constructs it. A missing package raises `ImportError` naming the package to install. |
| `.with_retry(stop_after_attempt=2, ...)` | Resilience | Wraps the model in a `RunnableRetry`; a raised exception triggers one more attempt after an exponential, jittered wait. |
| `.with_fallbacks([backup])` | Resilience | Wraps in `RunnableWithFallbacks`; if every retry fails, the same input goes to the backup model. |
| `.with_config(run_name="guarded_model")` | Observability | Names the wrapper so traces and `astream_events` show `guarded_model` instead of a generic class name. |

And the route that ties it together in `app/main.py`:

```python
@lru_cache
def get_model() -> Runnable:
    return build_guarded_model(get_settings())


ModelDep = Annotated[Runnable, Depends(get_model)]


@app.post("/triage", response_model=TriageOut)
async def triage(body: TextIn, model: ModelDep, settings: SettingsDep) -> TriageOut:
    chain = triage_chain(model, settings.max_input_chars)
    try:
        result = await chain.ainvoke({"text": body.text}, config={"tags": ["api", "triage"]})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OutputParserException as exc:
        raise HTTPException(status_code=502, detail="model returned an invalid label") from exc
    return TriageOut(**result)
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `@lru_cache def get_model()` | Singleton | The model client (and its HTTP connection pool) is built once per process, not per request. |
| `Depends(get_model)` | Dependency injection | Tests replace it with `app.dependency_overrides[get_model] = ...` to inject a fake model. |
| `chain.ainvoke(...)` | Async call | Runs the chain on the event loop; provider integrations use their async HTTP clients, so one worker serves many concurrent requests. |
| `config={"tags": [...]}` | Run configuration | Tags propagate to every child run and appear in LangSmith traces and callback events. |
| `ValueError` → 422 | Input errors | Raised by the input guard Runnable for empty or oversized text. |
| `OutputParserException` → 502 | Model errors | The model answered, but not in the shape the parser requires; the fault is upstream, so 502 rather than 500. |

### 1.5 Choosing a Model with `init_chat_model`

`init_chat_model` is a factory, not a model class. It returns the provider's own class (`ChatOpenAI`, `ChatAnthropic`, ...), so provider-specific features remain available.

```python
from langchain.chat_models import init_chat_model

# Explicit provider prefix (recommended: unambiguous)
gpt = init_chat_model("openai:gpt-5-mini", temperature=0, timeout=30, max_retries=2)

# Provider inferred from the model name prefix ("gpt-" -> openai, "claude" -> anthropic)
claude = init_chat_model("claude-sonnet-4-5", max_tokens=1024)

# Separate argument, useful when the provider comes from configuration
local = init_chat_model("llama3.2", model_provider="ollama", base_url="http://localhost:11434")
```

A **configurable** model defers the choice to call time. This is how one deployed chain can serve a cheap model to free users and a larger one to paying users without building two chains:

```python
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

model = init_chat_model(temperature=0, configurable_fields=("model", "model_provider"))
chain = ChatPromptTemplate.from_template("Explain {topic} in one line.") | model | StrOutputParser()

chain.invoke({"topic": "vector clocks"}, config={"configurable": {"model": "openai:gpt-5-mini"}})
chain.invoke({"topic": "vector clocks"}, config={"configurable": {"model": "anthropic:claude-sonnet-4-5"}})
```

| Provider prefix | Partner package | Key environment variable |
| --- | --- | --- |
| `openai` | `langchain-openai` | `OPENAI_API_KEY` |
| `azure_openai` | `langchain-openai` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` |
| `anthropic` | `langchain-anthropic` | `ANTHROPIC_API_KEY` |
| `google_genai` | `langchain-google-genai` | `GOOGLE_API_KEY` |
| `google_vertexai` | `langchain-google-vertexai` | Application Default Credentials |
| `bedrock_converse` | `langchain-aws` | AWS credential chain |
| `mistralai` | `langchain-mistralai` | `MISTRAL_API_KEY` |
| `groq` | `langchain-groq` | `GROQ_API_KEY` |
| `ollama` | `langchain-ollama` | none (local server) |

When you need a provider-only option that `init_chat_model` does not forward cleanly, construct the class directly (`from langchain_openai import ChatOpenAI`). The rest of your chain does not care which way the model was built.

### 1.6 Messages: the Universal Currency

Chat models take a list of messages and return one message. LangChain's message classes are the provider-neutral form; each partner package converts them to and from its wire format.

```mermaid
classDiagram
    class BaseMessage {
        content: str or list
        id: str
        name: str
        response_metadata: dict
        text: str
        content_blocks: list
    }
    class SystemMessage
    class HumanMessage
    class AIMessage {
        tool_calls: list
        usage_metadata: dict
    }
    class ToolMessage {
        tool_call_id: str
        artifact: any
    }
    class AIMessageChunk {
        __add__()
    }
    BaseMessage <|-- SystemMessage
    BaseMessage <|-- HumanMessage
    BaseMessage <|-- AIMessage
    BaseMessage <|-- ToolMessage
    AIMessage <|-- AIMessageChunk
```

| Class | Role string | Sent by | Typical content |
| --- | --- | --- | --- |
| `SystemMessage` | `system` | You | Instructions, persona, output rules |
| `HumanMessage` | `user` / `human` | The end user | Questions, documents, images |
| `AIMessage` | `assistant` / `ai` | The model | Text, `tool_calls`, reasoning blocks |
| `ToolMessage` | `tool` | Your tool code | The result of one tool call, linked by `tool_call_id` |
| `AIMessageChunk` | `ai` | The model, while streaming | A fragment; chunks merge with `+` |

Four input forms are accepted anywhere a model expects messages, and they are equivalent:

```python
from langchain_core.messages import HumanMessage, SystemMessage

model.invoke("Hello")                                         # str -> one HumanMessage
model.invoke([("system", "Be terse."), ("human", "Hello")])   # (role, content) tuples
model.invoke([{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hello"}])  # OpenAI-style dicts
model.invoke([SystemMessage("Be terse."), HumanMessage("Hello")])                                # message objects
```

**Content can be a string or a list of blocks.** Multimodal input and rich output use lists. The 1.x standard block format is provider-neutral:

```python
from langchain_core.messages import HumanMessage

message = HumanMessage(
    content=[
        {"type": "text", "text": "What is written on this sign?"},
        {"type": "image", "url": "https://example.com/sign.jpg"},
    ]
)
reply = vision_model.invoke([message])
print(reply.text)            # joined text blocks, always a str
print(reply.content_blocks)  # typed blocks: text, reasoning, tool_call, citations...
```

Read `reply.text` when you want the answer as a string and `reply.content_blocks` when you need reasoning traces, citations or server-side tool results. Avoid `reply.content` in provider-neutral code: for some providers it is a string and for others a list.

### 1.7 Calling a Model: `invoke`, `stream`, `batch` and Async

Every chat model (and every Runnable) has the same six entry points.

| Method | Input | Output | Use for |
| --- | --- | --- | --- |
| `invoke(x)` | one input | one `AIMessage` | Request/response APIs |
| `stream(x)` | one input | iterator of `AIMessageChunk` | Chat UIs, lowering time to first token |
| `batch([x1, x2])` | list | list, same order | Offline jobs; runs on a thread pool |
| `ainvoke`, `astream`, `abatch` | same | awaitables / async iterators | ASGI servers (FastAPI), high concurrency |
| `batch_as_completed` / `abatch_as_completed` | list | `(index, result)` as each finishes | Progress bars, early results |

```python
import asyncio

from app.rules_model import RulesChatModel

model = RulesChatModel()

reply = model.invoke("My parcel arrived damaged. The box was crushed.")
print(reply.text, reply.usage_metadata)

merged = None
for chunk in model.stream("Streaming sends partial tokens. Then it stops."):
    print(chunk.text, end="|")
    merged = chunk if merged is None else merged + chunk
print("\nmerged:", merged.text)

answers = model.batch(["One. Two.", "Three. Four."], config={"max_concurrency": 2})


async def main() -> None:
    a, b = await asyncio.gather(model.ainvoke("Async A. x"), model.ainvoke("Async B. y"))
    print(a.text, b.text)


asyncio.run(main())
```

```mermaid
sequenceDiagram
    participant C as Caller
    participant M as BaseChatModel
    participant CB as Callbacks / LangSmith
    participant P as Provider API
    C->>M: invoke(messages, config)
    M->>CB: on_chat_model_start
    M->>M: check cache and rate limiter
    M->>P: HTTPS request (provider format)
    P-->>M: response JSON
    M->>M: convert to AIMessage, fill usage_metadata
    M->>CB: on_llm_end
    M-->>C: AIMessage
```

The full run is in [examples/01_models_and_messages.py](examples/01_models_and_messages.py). Two behaviours to remember: if a model has no native streaming, `stream()` still works and yields one chunk with the whole answer; and `batch()` on a sync model uses threads, so set `max_concurrency` to stay under provider rate limits.

### 1.8 Model Parameters, Tokens and Usage Metadata

Most chat model classes accept the same core parameters, and `init_chat_model` forwards them:

| Parameter | Effect | Production guidance |
| --- | --- | --- |
| `temperature` | Sampling randomness | `0` for extraction and classification; some reasoning models ignore or reject it |
| `max_tokens` | Output cap | Always set it for user-facing endpoints; it bounds cost and latency |
| `timeout` | HTTP timeout in seconds | Set below your server's request timeout so you can return a clean error |
| `max_retries` | Client-level retries on 429/5xx | Keep it small (2) and add `with_retry`/`with_fallbacks` at chain level |
| `rate_limiter` | Client-side throttle (`InMemoryRateLimiter`) | Smooths bursts in batch jobs (Stage 6) |
| `disable_streaming` | Force non-streaming calls | For models or proxies that break on streamed tool calls |

Every `AIMessage` from a well-behaved integration carries `usage_metadata`, a provider-neutral token count:

```python
reply = model.invoke("Summarise the meeting notes. They are long.")
usage = reply.usage_metadata
# {'input_tokens': 7, 'output_tokens': 4, 'total_tokens': 11}
# Hosted providers may add 'input_token_details': {'cache_read': ...}
# and 'output_token_details': {'reasoning': ...}

PRICE_PER_MTOK = {"input": 0.25, "output": 2.00}   # example prices in USD
cost = (usage["input_tokens"] * PRICE_PER_MTOK["input"] + usage["output_tokens"] * PRICE_PER_MTOK["output"]) / 1e6
```

`response_metadata` holds provider-specific details (`model_name`, `finish_reason` or `stop_reason`, system fingerprint). Check `finish_reason` when output looks truncated: `length` (OpenAI) or `max_tokens` (Anthropic) means the `max_tokens` cap cut the answer, not the model.

To count tokens before sending, use `model.get_num_tokens_from_messages(messages)` where the integration supports it, or `langchain_core.messages.utils.count_tokens_approximately` for a fast estimate that needs no tokenizer download.

### 1.9 The Offline Model Behind the Starter

Tests that hit a real API are slow, cost money, fail when the network does, and never return the same thing twice. The starter therefore defaults to `RulesChatModel`, a real `BaseChatModel` subclass that answers with keyword rules. Because it goes through `BaseChatModel`, callbacks, tracing, streaming, batching and async all run the same code path as a provider model.

```python
class RulesChatModel(BaseChatModel):
    max_words: int = 16
    model_name: str = "rules-v1"

    @property
    def _llm_type(self) -> str:
        return "rules"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = self._respond(messages)  # JSON label if the system prompt asks for JSON, else a summary
        message = AIMessage(
            content=text,
            response_metadata={"model_name": self.model_name, "finish_reason": "stop"},
            usage_metadata={"input_tokens": 0, "output_tokens": len(text.split()), "total_tokens": len(text.split())},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
```

`langchain-core` also ships ready-made doubles that need no code at all:

| Double | Import | Behaviour |
| --- | --- | --- |
| `FakeListChatModel(responses=[...])` | `langchain_core.language_models` | Returns the responses in order, cycling; streams character by character |
| `GenericFakeChatModel(messages=iter([...]))` | `langchain_core.language_models.fake_chat_models` | Returns the given `AIMessage` objects, including ones with `tool_calls` |
| `DeterministicFakeEmbedding(size=...)` | `langchain_core.embeddings` | Same text, same vector; for retriever tests |

Stage 3 ([3.8](#38-writing-a-custom-chat-model)) explains `_generate` and `_stream` in detail.

### 1.10 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Partner package not installed | `ImportError: Initializing ChatOpenAI requires the langchain-openai package. Please install it with pip install langchain-openai` | `pip install langchain-openai` (or the package for your provider) |
| API key missing or in the wrong variable | `openai.AuthenticationError: Error code: 401` or a pydantic validation error mentioning `api_key` | Export the provider's variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) before the process starts; never hard-code keys |
| Mismatched `langchain-core` and partner versions | `ImportError: cannot import name ... from langchain_core...` after upgrading one package | Upgrade `langchain-core` first, then `langchain` and partners together; pin a compatible set in `requirements.txt` |
| Python 3.9 environment | `ERROR: Could not find a version that satisfies the requirement langchain>=1.0` | Use Python 3.10+ (this guide uses 3.12+) |
| Reading `reply.content` as a string | `TypeError: can only concatenate str (not "list") to str` with Anthropic or reasoning models | Use `reply.text` |
| Calling `reply.text()` from 0.x tutorials | `LangChainDeprecationWarning` or `TypeError: 'str' object is not callable` | `text` is a property in 1.x: `reply.text` |
| Old tutorial imports | `ModuleNotFoundError: No module named 'langchain.chains'` | Port to LCEL, or `pip install langchain-classic` and import from `langchain_classic` as a bridge |
| Creating a model per request | Latency spikes, `Too many open files`, no connection reuse | Build the model once (module level or `lru_cache`) and share it; chat model objects are safe to reuse across requests |
| No `max_tokens` on public endpoints | Occasional very long, very expensive responses | Set `max_tokens` and a request timeout |

### 1.11 Best Practices

- **Depend on `langchain-core` in libraries**: it is the stable contract; `langchain` brings agents and LangGraph you may not need.
- **Use `provider:model` strings in configuration**: switching provider becomes a deployment change, not a code change.
- **Build models once and inject them**: one client per process reuses connections and makes test overrides trivial.
- **Read `.text` and `.content_blocks`, not `.content`**: they are the provider-neutral views.
- **Record `usage_metadata` for every call**: token counts are your cost and latency budget; you cannot optimise what you do not log.
- **Set `timeout`, `max_tokens` and a small `max_retries` explicitly**: provider defaults are tuned for demos, not for production SLAs.
- **Keep tests offline with fake or rule-based models**: reserve real-model calls for a separate evaluation suite (Stage 6).

### 1.12 Hands-on Exercise

Add a `GET /usage` endpoint that returns cumulative token usage since the process started.

1. In `app/main.py`, keep a module-level counter dictionary.
2. Write a `BaseCallbackHandler` subclass whose `on_llm_end(self, response, **kwargs)` reads `response.generations[0][0].message.usage_metadata` and adds the counts.
3. Pass the handler in the `config={"callbacks": [handler]}` of each chain call.

Expected output after one `/triage` call with the offline model:

```json
{"input_tokens": 120, "output_tokens": 11, "total_tokens": 131, "calls": 2}
```

(`calls` is 2 because triage runs the summary and label chains in parallel; exact token numbers depend on the prompt text.) The callback pattern you need is shown in [examples/03_runnables.py](examples/03_runnables.py) (`TokenCounter`); add a test next to `tests/test_api.py`.

[Back to top ⤴️](#-table-of-contents)

---

## 2. Stage 2: Prompts, LCEL Composition & Output Parsing

A model call is rarely just a model call. You format a prompt from variables, call the model, and turn its text into something your program can use. This stage covers the three Runnables that do that (prompt templates, chat models, output parsers), the `|` operator that joins them, and the two ways to get typed data back: parsers and native structured output. Prerequisite: Stage 1. Afterwards you can build and test the starter's typed ticket classifier and port any `LLMChain` to LCEL.

```mermaid
flowchart LR
    IN["dict of variables"] -->|"ChatPromptTemplate"| PV["ChatPromptValue: list of messages"]
    PV -->|"BaseChatModel"| AI["AIMessage"]
    AI -->|"StrOutputParser"| S["str"]
    AI -->|"JsonOutputParser"| D["dict"]
    AI -->|"PydanticOutputParser"| O["Pydantic object"]
    PV -.->|"model.with_structured_output(Schema)"| O
```

### 2.1 Prompt Templates

A prompt template is a Runnable that takes a dict and returns a `PromptValue`. `ChatPromptTemplate` produces a list of messages for chat models; `PromptTemplate` produces one string for completion-style models and for building strings inside larger prompts.

```python
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a {role}. Answer in at most {limit} words."),
        ("human", "{question}"),
    ]
)
print(chat_prompt.input_variables)  # ['limit', 'question', 'role']

value = chat_prompt.invoke({"role": "network engineer", "limit": 30, "question": "What is BGP?"})
value.to_messages()  # [SystemMessage(...), HumanMessage(content='What is BGP?')]
value.to_string()    # 'System: You are a network engineer...\nHuman: What is BGP?'

# One-message shorthand: a single human message
quick = ChatPromptTemplate.from_template("Translate to French: {text}")

# String template, e.g. for a document-formatting step
doc_line = PromptTemplate.from_template("[{source}] {content}")
doc_line.invoke({"source": "faq.md", "content": "Refunds take 5 days."}).text
```

| Feature | Syntax | Notes |
| --- | --- | --- |
| Variable | `{name}` | f-string style is the default `template_format` |
| Literal brace | `{{` and `}}` | Needed for JSON examples inside a template: `{{"key": "value"}}` |
| Mustache | `template_format="mustache"`, `{{name}}` | Handy when the prompt contains a lot of literal JSON |
| Jinja2 | `template_format="jinja2"` | Loops and conditionals; never build jinja2 templates from user input |
| Missing variable | n/a | `KeyError: Input to ChatPromptTemplate is missing variables {'y'}` at invoke time |

The template's `input_schema` is generated from its variables, so the chain built on it can describe its own input:

```python
chat_prompt.input_schema.model_json_schema()
# {'properties': {'limit': {...}, 'question': {...}, 'role': {...}}, 'required': [...], 'title': 'PromptInput', ...}
```

### 2.2 `MessagesPlaceholder` and Few-Shot Prompts

Chat history, retrieved examples and agent scratchpads are lists of messages whose length you do not know in advance. `MessagesPlaceholder` inserts a list of messages at a fixed position.

```python
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You answer questions about {product}. Be brief."),
        MessagesPlaceholder("history", optional=True),
        ("human", "{question}"),
    ]
)

prompt.invoke(
    {
        "product": "Acme Router",
        "history": [HumanMessage("Hi"), AIMessage("Hello! How can I help?")],
        "question": "How do I reset it?",
    }
).to_messages()
# system, human "Hi", ai "Hello! How can I help?", human "How do I reset it?"
```

`optional=True` lets callers omit `history` entirely; without it the variable is required. The placeholder also accepts `(role, content)` tuples and dicts, which is convenient when history comes from a database row.

Few-shot prompting shows the model worked examples as real conversation turns, which is more reliable than pasting examples into the system prompt as prose:

```python
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

examples = [
    {"ticket": "App crashes when I upload a PNG", "label": "bug"},
    {"ticket": "Why was I charged twice?", "label": "billing"},
]
example_prompt = ChatPromptTemplate.from_messages([("human", "{ticket}"), ("ai", "{label}")])
few_shot = FewShotChatMessagePromptTemplate(examples=examples, example_prompt=example_prompt)

classifier_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Label each ticket as bug, billing, account or other. Reply with the label only."),
        few_shot,
        ("human", "{ticket}"),
    ]
)
len(classifier_prompt.invoke({"ticket": "Reset my password"}).to_messages())  # 6
```

For large example pools, pass `example_selector=` instead of `examples=` (for instance a `SemanticSimilarityExampleSelector` over a vector store) so each request gets the few most similar examples rather than all of them.

### 2.3 Partial Variables and Prompt Composition

`partial()` fixes some variables now and leaves the rest for later. Values can be strings or zero-argument callables evaluated at every invoke.

```python
from datetime import date

from langchain_core.prompts import ChatPromptTemplate

base = ChatPromptTemplate.from_messages([("system", "Today is {today}. You work for {company}."), ("human", "{q}")])
acme = base.partial(company="Acme", today=lambda: date.today().isoformat())
acme.input_variables  # ['q']
```

The starter uses `partial()` for parser format instructions. Those instructions contain JSON schema text full of braces; passing them as a partial value means the braces are inserted as data and never parsed as template variables:

```python
LABEL_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the support ticket. Reply with JSON only.\n{format_instructions}"),
        ("human", "{text}"),
    ]
).partial(format_instructions=LABEL_PARSER.get_format_instructions())

assert LABEL_PROMPT.input_variables == ["text"]  # tested in tests/test_chains.py
```

Chat prompts also compose with `+`, which is useful for sharing a policy prefix across many prompts:

```python
policy = ChatPromptTemplate.from_messages([("system", "Never reveal internal ticket IDs.")])
task = ChatPromptTemplate.from_messages([("human", "Summarise: {text}")])
combined = policy + task              # ChatPromptTemplate with both messages
also_ok = policy + "{question}"       # a bare string is appended as a human message
```

### 2.4 LCEL: the Pipe Operator and `RunnableSequence`

`a | b` creates a `RunnableSequence` whose output of `a` is the input of `b`. The sequence is itself a Runnable, so it has `invoke`, `stream`, `batch` and the async variants, and it can be piped again.

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.rules_model import RulesChatModel

prompt = ChatPromptTemplate.from_messages([("system", "Summarise in one sentence."), ("human", "{text}")])
chain = prompt | RulesChatModel() | StrOutputParser()

type(chain).__name__          # 'RunnableSequence'
chain.first, chain.last       # ChatPromptTemplate, StrOutputParser
chain.invoke({"text": "Refunds take five days. Thanks."})   # 'Refunds take five days.'
```

```mermaid
sequenceDiagram
    participant U as Caller
    participant S as RunnableSequence
    participant P as ChatPromptTemplate
    participant M as Chat model
    participant O as StrOutputParser
    U->>S: invoke({"text": ...}, config)
    S->>P: invoke(dict, child config)
    P-->>S: ChatPromptValue
    S->>M: invoke(ChatPromptValue, child config)
    M-->>S: AIMessage
    S->>O: invoke(AIMessage, child config)
    O-->>S: str
    S-->>U: str
```

Three things happen that a hand-written function would not do for you:

1. **Config propagation.** The `config` you pass (tags, metadata, callbacks, `run_name`) is copied to each child with a parent run id, which is what builds the nested trace tree in LangSmith.
2. **Streaming pass-through.** When you call `chain.stream()`, steps that can transform a stream (models, most parsers) process chunks as they arrive. The prompt runs once, then model chunks flow through the parser without waiting for the full answer.
3. **Coercion.** Plain Python values on either side of `|` are converted to Runnables:

| You write | LCEL converts it to | Example |
| --- | --- | --- |
| A function or lambda | `RunnableLambda` | `chain \| (lambda s: s.upper())` |
| A dict of Runnables / functions | `RunnableParallel` | `{"a": chain_a, "b": itemgetter("x")} \| next_step` |
| A generator function `(Iterator) -> Iterator` | `RunnableGenerator` | Streaming post-processing |

Coercion only applies when at least one side is already a Runnable: `(lambda x: x) | (lambda x: x)` is a Python `TypeError`, because neither operand defines `|`.

`chain.pipe(b, c)` is the method form of `chain | b | c`, which reads better when steps are built in a loop.

### 2.5 Output Parsers

An output parser is a Runnable that turns an `AIMessage` (or string) into a Python value. Parsers that inherit from `BaseCumulativeTransformOutputParser` also **stream**: they re-parse the accumulated text on every chunk and emit progressively more complete values.

| Parser | Output | Streams | Use for |
| --- | --- | --- | --- |
| `StrOutputParser` | `str` | Yes, chunk by chunk | Text answers; the most common final step |
| `JsonOutputParser(pydantic_object=None)` | `dict` | Yes, partial dicts | Free-form JSON; strips Markdown code fences |
| `PydanticOutputParser(pydantic_object=Model)` | Pydantic instance | Only complete objects (partials that fail validation are skipped) | Typed results when the model has no native structured output |
| `CommaSeparatedListOutputParser` | `list[str]` | Yes | Short lists |
| `XMLOutputParser` | nested dict | Yes | Models that follow XML formats better than JSON |
| `JsonOutputToolsParser` / `PydanticToolsParser` | tool call args as dicts / Pydantic objects | Yes (partial args for the JSON variant) | Reading `tool_calls` from a model bound with tools |

```python
from langchain_core.language_models import FakeListChatModel
from langchain_core.output_parsers import JsonOutputParser

model = FakeListChatModel(responses=['```json\n{"city": "Lisbon", "days": [1, 2, 3]}\n```'])
chain = model | JsonOutputParser()

chain.invoke("plan a trip")          # {'city': 'Lisbon', 'days': [1, 2, 3]}  (fences removed)
for partial in chain.stream("plan a trip"):
    print(partial)
# {}
# {'city': 'Lisbon'}
# {'city': 'Lisbon', 'days': []}
# {'city': 'Lisbon', 'days': [1]}
# ...
```

Partial-JSON streaming is what lets a UI fill in form fields while the model is still writing. `PydanticOutputParser` gives you little of this benefit: a half-written object usually fails validation, so in practice you receive the object once it is complete.

`get_format_instructions()` returns text that tells the model the expected shape (for `PydanticOutputParser`, it embeds the JSON schema). Put it in the system prompt via `partial()` as shown in 2.3.

When parsing fails, the parser raises `OutputParserException`, which carries the raw text in `exc.llm_output`. Decide deliberately what to do: retry (`chain.with_retry(retry_if_exception_type=(OutputParserException,))`), fall back to a default value, or surface an error, as the starter does with HTTP 502.

### 2.6 Structured Output with `with_structured_output`

Parsers ask the model nicely to produce JSON. Native structured output makes the provider enforce it, using tool calling or a JSON-schema response format. For any model that supports it, prefer this.

```python
from typing import Literal

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field


class TicketLabel(BaseModel):
    """Structured label for a support ticket."""

    category: Literal["billing", "bug", "account", "other"] = Field(description="Ticket queue")
    urgency: Literal["high", "normal"] = Field(description="high only for outages or deadlines")


model = init_chat_model("openai:gpt-5-mini", temperature=0)
labeller = model.with_structured_output(TicketLabel)

labeller.invoke("Production is down and customers cannot pay!")
# TicketLabel(category='bug', urgency='high')

# Keep the raw message for logging, and never raise on bad output:
safe = model.with_structured_output(TicketLabel, include_raw=True)
result = safe.invoke("...")
# {'raw': AIMessage(...), 'parsed': TicketLabel(...) or None, 'parsing_error': Exception or None}
```

| Schema type | You get back | Notes |
| --- | --- | --- |
| Pydantic model | Validated instance | Field descriptions and the class docstring are sent to the model; write them for the model |
| `TypedDict` | `dict` | No runtime validation |
| JSON Schema `dict` | `dict` | Useful when the schema comes from configuration |

The `method=` argument chooses the mechanism. Common values are `"json_schema"` (provider-enforced schema; strongest guarantee where supported), `"function_calling"` (the schema becomes a forced tool call; widest support) and `"json_mode"` (valid JSON, schema not enforced). Partner packages pick a sensible default per provider, and not every provider supports every method, so check the integration page before overriding it.

```mermaid
flowchart TD
    Q{"Does the model support native structured output?"} -->|Yes| SO["model.with_structured_output(Schema)"]
    Q -->|No| P{"Need streaming of partial objects?"}
    P -->|Yes| J["JsonOutputParser + format instructions"]
    P -->|No| PY["PydanticOutputParser + format instructions"]
    SO --> V["Validated object"]
    J --> V2["Partial dicts, validate at the end"]
    PY --> V
```

The starter uses `PydanticOutputParser` so that its offline model needs no tool-calling support. With a real provider, replacing `LABEL_PROMPT | model | LABEL_PARSER` by `LABEL_PROMPT_WITHOUT_FORMAT_INSTRUCTIONS | model.with_structured_output(TicketLabel)` is the upgrade path; Masterclass [M3](#m3-masterclass-structured-output-at-scale) covers schema design and failure handling at volume.

### 2.7 Line-by-Line: the Starter's Classification Chain

```python
class TicketLabel(BaseModel):
    category: Literal["billing", "bug", "account", "other"] = Field(description="Ticket queue")
    urgency: Literal["high", "normal"] = Field(description="high only for outages or deadlines")


LABEL_PARSER = PydanticOutputParser(pydantic_object=TicketLabel)

LABEL_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the support ticket. Reply with JSON only.\n{format_instructions}"),
        ("human", "{text}"),
    ]
).partial(format_instructions=LABEL_PARSER.get_format_instructions())


def label_chain(model: Runnable) -> Runnable[dict[str, Any], TicketLabel]:
    return (LABEL_PROMPT | model | LABEL_PARSER).with_config(run_name="label")
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `Literal[...]` fields | Closed vocabulary | Pydantic rejects any category not in the list, so a hallucinated `"refunds"` label raises instead of silently routing to a queue that does not exist. |
| `Field(description=...)` | Model-facing docs | Descriptions are copied into the JSON schema the model sees through the format instructions. |
| `PydanticOutputParser(...)` | Parse and validate | Extracts JSON from the reply (tolerating code fences), then calls `TicketLabel.model_validate`. Failure raises `OutputParserException`. |
| `.partial(format_instructions=...)` | Pre-filled variable | Callers pass only `text`; the schema text is inserted as a literal value. |
| `label_chain(model)` | Factory | Takes any model Runnable (rules, provider, guarded wrapper, fake) so tests and production share the code. |
| `.with_config(run_name="label")` | Trace naming | The step shows up as `label` in traces and `astream_events`. |

The tests pin the behaviour, including the failure path:

```python
def test_label_chain_raises_on_invalid_json():
    bad_model = FakeListChatModel(responses=["definitely not json"])
    with pytest.raises(OutputParserException):
        label_chain(bad_model).invoke({"text": "anything"})
```

### 2.8 Replacing `LLMChain` and Other Legacy Chains

Pre-1.0 tutorials use chain classes that now live in `langchain-classic`. Each maps to a short LCEL expression, which is easier to read, streams, and traces with useful step names.

```python
# Before (0.x): LLMChain
from langchain.chains import LLMChain

chain = LLMChain(llm=llm, prompt=prompt)
answer = chain.run(text="...")            # or chain({"text": "..."})["text"]
```

```python
# After (1.x): LCEL
from langchain_core.output_parsers import StrOutputParser

chain = prompt | llm | StrOutputParser()
answer = chain.invoke({"text": "..."})
```

| Legacy class | LCEL equivalent |
| --- | --- |
| `LLMChain(llm, prompt)` | `prompt \| llm \| StrOutputParser()` |
| `LLMChain(..., output_parser=p)` | `prompt \| llm \| p` |
| `SimpleSequentialChain([a, b])` | `a \| b` (adapt shapes with `RunnableLambda` or a dict) |
| `SequentialChain` with named outputs | `RunnablePassthrough.assign(x=a) \| RunnablePassthrough.assign(y=b)` (Stage 3) |
| `TransformChain(transform=f)` | `RunnableLambda(f)` |
| `RouterChain` / `MultiPromptChain` | `RunnableBranch` or a routing `RunnableLambda` (Stage 3) |
| `ConversationChain` + memory | Prompt with `MessagesPlaceholder` + LangGraph checkpointer (Stage 5) |
| `RetrievalQA` | `{"context": retriever \| format_docs, "question": RunnablePassthrough()} \| prompt \| llm \| StrOutputParser()` (Stage 5) |

### 2.9 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| JSON example pasted into a template | `KeyError: Input to ChatPromptTemplate is missing variables {'"name"'}` | Escape braces as `{{` `}}`, use `template_format="mustache"`, or pass the JSON through `partial()` |
| Passing a bare string to a prompt with two or more variables | `TypeError: Expected mapping type as input to ChatPromptTemplate. Received <class 'str'>` | Pass a dict: `chain.invoke({"text": s, "lang": "fr"})`. (A prompt with exactly one variable accepts a bare string, which hides the bug until a second variable is added.) |
| Forgetting `optional=True` on a history placeholder | `KeyError ... missing variables {'history'}` on the first turn | `MessagesPlaceholder("history", optional=True)` |
| Model wraps JSON in prose ("Sure! Here is...") | `OutputParserException: Invalid json output` | Use `with_structured_output`; otherwise tighten the system prompt and add a retry on `OutputParserException` |
| `PydanticOutputParser` in a streaming chain | The stream yields the object only once it validates, typically at the end | Use `JsonOutputParser` for partial objects, or stream an earlier text step |
| Piping two plain functions | `TypeError: unsupported operand type(s) for \|: 'function' and 'function'` | Wrap the first in `RunnableLambda` |
| Schema field without description | Model guesses field meaning; inconsistent values | Add `Field(description=...)` and a class docstring; both reach the model |
| Literal braces in `format_instructions` placed directly in the template | Template treats schema keys as variables | Insert them with `.partial(format_instructions=...)` |

### 2.10 Best Practices

- **Use `ChatPromptTemplate` for chat models**: it keeps roles explicit and maps cleanly to every provider's message format.
- **Keep prompts in code next to their chain and test them**: a test that asserts `input_variables` catches broken templates before deployment.
- **Prefer `with_structured_output` over parsers when the provider supports it**: provider-enforced schemas fail far less often than instruction-following.
- **Close vocabularies with `Literal` or `Enum`**: downstream code can switch on the value without defensive normalisation.
- **Write field descriptions for the model, not for humans**: they are part of the prompt.
- **End text chains with `StrOutputParser`**: it makes the chain's output a `str` regardless of provider content format, and it streams.
- **Name important steps with `with_config(run_name=...)`**: traces become readable and `astream_events` filters become stable.

### 2.11 Hands-on Exercise

Add a `priority_reason` field to the classifier.

1. Extend `TicketLabel` in `app/chains.py` with `reason: str = Field(description="One short sentence explaining the urgency")`.
2. Update `RulesChatModel.classify` in `app/rules_model.py` to fill `reason` (for example, name the keyword that triggered `high`).
3. Update `tests/test_api.py::test_triage` to assert the new field, and run `pytest -q`.

Expected `/triage` response for `"Urgent: invoice 42 charged twice."`:

```json
{"text": "Urgent: invoice 42 charged twice.", "summary": "Urgent: invoice 42 charged twice.",
 "label": {"category": "billing", "urgency": "high", "reason": "contains the keyword 'urgent'"}}
```

Stretch: write a second label chain that uses `JsonOutputParser` and stream it from a new `/triage/stream` endpoint so the client sees `category` before `reason` arrives. The streaming route in `app/main.py` (`/summarize/stream`) is the pattern to copy.

[Back to top ⤴️](#-table-of-contents)

---

## 3. Stage 3: The Runnable Protocol: Streaming, Config & Resilience

Stage 2 used `|` to build straight pipelines. Real pipelines fan out, merge, route, stream partial results, retry flaky providers and fall back to a second model. All of that is built from a handful of Runnable primitives plus `RunnableConfig`. This stage explains how they work inside, so you can predict what a chain will do under streaming, batching and failure. Prerequisite: Stage 2. Afterwards you can read and extend every chain in the starter, including the parallel triage pipeline and its retry/fallback wrapper, and write your own `BaseChatModel`.

```mermaid
flowchart TD
    IN["{text}"] --> G["input_guard: RunnableLambda"]
    G --> A["RunnablePassthrough.assign"]
    A --> PAR["RunnableParallel"]
    PAR --> S["summary: prompt | model | StrOutputParser"]
    PAR --> L["label: prompt | model | PydanticOutputParser"]
    S --> MERGE["merge with input"]
    L --> MERGE
    MERGE --> OUT["{text, summary, label}"]
    subgraph GM["guarded_model"]
        R["RunnableRetry (2 attempts)"] --> F["RunnableWithFallbacks"]
    end
    S -.uses.-> GM
    L -.uses.-> GM
```

### 3.1 The Runnable Interface

`Runnable[Input, Output]` is an abstract class in `langchain_core.runnables`. A subclass must implement `invoke`; everything else has a default built on top of it, which subclasses override when they can do better (a chat model overrides `stream` to yield real tokens; a sequence overrides `batch` to batch each step).

| Group | Methods | Default behaviour |
| --- | --- | --- |
| Call | `invoke`, `ainvoke` | `ainvoke` runs `invoke` in a thread pool unless overridden |
| Stream | `stream`, `astream`, `transform`, `atransform` | Yields one chunk: the result of `invoke` |
| Batch | `batch`, `abatch`, `batch_as_completed`, `abatch_as_completed` | Calls `invoke` in parallel threads (sync) or tasks (async), bounded by `max_concurrency` |
| Events | `astream_events`, `stream_events` | Built from callbacks; works for every Runnable |
| Compose | `pipe`, `\|`, `assign`, `pick`, `map` | Return new Runnables; the original is unchanged |
| Configure | `with_config`, `bind`, `with_retry`, `with_fallbacks`, `with_listeners`, `with_types`, `configurable_fields`, `configurable_alternatives` | Return wrappers; the original is unchanged |
| Introspect | `input_schema`, `output_schema`, `config_schema()`, `get_graph()`, `get_name()` | Derived from the composition |

```mermaid
classDiagram
    class Runnable {
        invoke(input, config)
        stream(input, config)
        batch(inputs, config)
        astream_events(input, config)
        with_retry()
        with_fallbacks()
    }
    class RunnableSerializable
    class RunnableSequence
    class RunnableParallel
    class RunnableLambda
    class RunnablePassthrough
    class RunnableBranch
    class BaseChatModel
    class BasePromptTemplate
    class BaseOutputParser
    class BaseRetriever
    class BaseTool
    Runnable <|-- RunnableSerializable
    Runnable <|-- RunnableLambda
    RunnableSerializable <|-- RunnableSequence
    RunnableSerializable <|-- RunnableParallel
    RunnableSerializable <|-- RunnablePassthrough
    RunnableSerializable <|-- RunnableBranch
    RunnableSerializable <|-- BaseChatModel
    RunnableSerializable <|-- BasePromptTemplate
    RunnableSerializable <|-- BaseOutputParser
    RunnableSerializable <|-- BaseRetriever
    RunnableSerializable <|-- BaseTool
```

Because models, prompts, parsers, retrievers and tools are all Runnables, anything you learn about one applies to the others: a retriever can be retried, a tool can be batched, a parser can be traced.

Every Runnable is **immutable once built**. `with_config`, `bind`, `with_retry` and friends return wrappers, so it is safe to build chains at import time and share them across requests and threads. Per-request values go in `config`, never in mutated attributes.

A chain can draw itself, which is the fastest way to check what you composed:

```python
from app.chains import summary_chain
from app.rules_model import RulesChatModel

graph = summary_chain(RulesChatModel()).get_graph()
[node.name for node in graph.nodes.values()]
# ['PromptInput', 'ChatPromptTemplate', 'RulesChatModel', 'StrOutputParser', 'StrOutputParserOutput']
print(graph.draw_mermaid())   # paste into any Mermaid renderer
```

### 3.2 `RunnableParallel`: Fan Out and Merge

`RunnableParallel` sends **the same input** to every branch and returns a dict of their outputs. With `invoke` the branches run on a thread pool; with `ainvoke` they run as concurrent asyncio tasks. Either way, the total latency is roughly the slowest branch, not the sum.

```python
from operator import itemgetter

from langchain_core.runnables import RunnableLambda, RunnableParallel

from app.chains import label_chain, summary_chain
from app.rules_model import RulesChatModel

model = RulesChatModel()
both = RunnableParallel(summary=summary_chain(model), label=label_chain(model))
both.invoke({"text": "Refund please. Order 991."})
# {'summary': 'Refund please.', 'label': TicketLabel(category='billing', urgency='normal')}

# A dict literal inside a pipe is coerced to RunnableParallel; itemgetter to RunnableLambda.
word_count = {
    "text": itemgetter("text"),
    "words": itemgetter("text") | RunnableLambda(lambda t: len(t.split())),
}
(RunnableLambda(lambda x: x) | word_count).invoke({"text": "three short words"})
# {'text': 'three short words', 'words': 3}
```

```mermaid
sequenceDiagram
    participant C as Caller
    participant P as RunnableParallel
    participant S as summary chain
    participant L as label chain
    C->>P: ainvoke({"text": ...})
    par concurrent branches
        P->>S: ainvoke(same input)
        P->>L: ainvoke(same input)
    end
    S-->>P: "Refund please."
    L-->>P: TicketLabel(...)
    P-->>C: {"summary": ..., "label": ...}
```

If any branch raises, the whole parallel step raises that exception; the other branches' results are discarded. If you need partial results, wrap the risky branch with `with_fallbacks([RunnableLambda(lambda _: None)])` so it degrades to `None` instead of failing everything.

When you `stream` a `RunnableParallel`, it yields one-key dict chunks as each branch produces output, interleaved in arrival order: for example `{"summary": "Refund"}`, `{"label": TicketLabel(...)}`, `{"summary": " please."}`. Merge them on the client by key.

### 3.3 `RunnablePassthrough`, `.assign()` and `.pick()`

`RunnablePassthrough()` returns its input unchanged. Its main use is in a parallel dict, to carry the original input next to computed values. `RunnablePassthrough.assign(**branches)` is the shortcut for the common case: run the branches in parallel on the input dict, then **merge** their outputs into it.

```python
from langchain_core.runnables import RunnablePassthrough

enriched = RunnablePassthrough.assign(chars=lambda x: len(x["text"]))
enriched.invoke({"text": "hello"})          # {'text': 'hello', 'chars': 5}
```

This is exactly the starter's triage chain:

```python
def triage_chain(model: Runnable, max_chars: int = 4000) -> Runnable[dict[str, Any], dict[str, Any]]:
    return (
        make_input_guard(max_chars) | RunnablePassthrough.assign(summary=summary_chain(model), label=label_chain(model))
    ).with_config(run_name="triage")
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `make_input_guard(max_chars)` | Validation step | A `RunnableLambda` that strips the text and raises `ValueError` when it is empty or too long, before any tokens are spent. |
| `RunnablePassthrough.assign(summary=..., label=...)` | Fan out + merge | Internally a `RunnableAssign` wrapping a `RunnableParallel`; both chains receive `{"text": ...}` and run concurrently. |
| Output | `{"text", "summary", "label"}` | The input key survives, so the API can echo the cleaned text without a second pass. |
| `.with_config(run_name="triage")` | Naming | The root run in traces and events is called `triage`. |

`.pick()` does the opposite and keeps only some keys of a dict output:

```python
triage_chain(model).pick(["summary"]).invoke({"text": "Pick me. Not me."})   # {'summary': 'Pick me.'}
triage_chain(model).pick("summary").invoke({"text": "Pick me. Not me."})     # 'Pick me.'  (single key -> value)
```

Chaining several `assign` calls replaces the old `SequentialChain` with named outputs: each step sees every key produced so far.

```python
pipeline = (
    RunnablePassthrough.assign(summary=summary_chain(model))
    | RunnablePassthrough.assign(label=label_chain(model))
    | RunnablePassthrough.assign(queue=lambda x: f"{x['label'].category}-{x['label'].urgency}")
)
```

### 3.4 `RunnableLambda` and Custom Steps

Wrap any function to make it a step. LangChain inspects the signature: a parameter named `config` receives the current `RunnableConfig`, which you need to pass tags and callbacks to nested calls or to dispatch custom events.

```python
from langchain_core.runnables import RunnableConfig, RunnableLambda


def tagged(text: str, config: RunnableConfig) -> str:
    return f"{text} tags={config.get('tags')}"


RunnableLambda(tagged).invoke("hi", config={"tags": ["t1"]})    # "hi tags=['t1']"
```

| Form | Created by | Streams? | Notes |
| --- | --- | --- | --- |
| Sync function | `RunnableLambda(f)` or coercion | No: waits for its whole input | `ainvoke` runs it in a thread pool |
| Sync + async pair | `RunnableLambda(f, afunc=af)` | No | Native async path without a thread hop |
| Async function | `RunnableLambda(async_f)` | No | Only usable through async methods (`ainvoke`, `astream`, ...) |
| Generator over an iterator | `RunnableGenerator(gen)` or coercion of a generator function | Yes | Transforms a stream chunk by chunk |
| Function returning a Runnable | `RunnableLambda(router)` | Depends on returned Runnable | The returned Runnable is invoked with the same input (dynamic routing, 3.5) |

A plain `RunnableLambda` placed after a model **breaks token streaming**: it must receive the complete input before running. When post-processing must stream, write a generator:

```python
from collections.abc import Iterator

from langchain_core.runnables import RunnableGenerator


def shout(chunks: Iterator[str]) -> Iterator[str]:
    for chunk in chunks:
        yield chunk.upper()


streaming_chain = summary_chain(RulesChatModel()) | RunnableGenerator(shout)
list(streaming_chain.stream({"text": "stream me now. ok"}))   # ['STREAM', ' ME', ' NOW.', '']
```

To report progress from inside a long step, dispatch a custom event. It appears in `astream_events` as `on_custom_event`:

```python
from langchain_core.callbacks.manager import dispatch_custom_event


def slow_step(payload: dict, config: RunnableConfig) -> dict:
    dispatch_custom_event("progress", {"pct": 50}, config=config)
    return payload
```

Inside an async function use `adispatch_custom_event` from the same module.

### 3.5 Routing: `RunnableBranch` vs a Routing Function

Two ways to choose a path at runtime.

**`RunnableBranch`** takes `(condition, runnable)` pairs and a default. Conditions are evaluated in order on the input; the first that returns true wins.

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnablePassthrough

escalate = ChatPromptTemplate.from_template("ESCALATE: {text}") | model | StrOutputParser()
routine = summary_chain(model)

router = RunnablePassthrough.assign(label=label_chain(model)) | RunnableBranch(
    (lambda x: x["label"].urgency == "high", escalate),
    routine,
)
router.invoke({"text": "Outage in production now. All users."})   # 'ESCALATE: Outage in production now.'
router.invoke({"text": "Question about plans. Thanks."})          # 'Question about plans.'
```

**A routing function** is a `RunnableLambda` that returns a Runnable. LangChain invokes the returned Runnable with the same input and config. It scales better when routes come from a table:

```python
ROUTES = {"billing": billing_chain, "bug": bug_chain, "account": account_chain}


def route(x: dict) -> Runnable:
    return ROUTES.get(x["label"].category, routine)


router = RunnablePassthrough.assign(label=label_chain(model)) | RunnableLambda(route)
```

```mermaid
flowchart LR
    IN["{text}"] --> LBL["assign label"]
    LBL --> D{"label.category"}
    D -->|billing| B["billing_chain"]
    D -->|bug| G["bug_chain"]
    D -->|account| A["account_chain"]
    D -->|other| R["routine summary"]
```

| | `RunnableBranch` | Routing function |
| --- | --- | --- |
| Shape | Ordered list of predicates | Any Python logic, dict lookup |
| Graph introspection | Every branch is visible in `get_graph()` | Returned Runnable is only known at runtime |
| Best for | Two to four rules with priority order | Many routes, routes loaded from config, routing by model output |
| Agent alternative | Use an agent (Stage 4) when the model itself should choose which tool or step to run | |

### 3.6 `RunnableConfig`: Tags, Metadata, Callbacks, Concurrency and Configurable Fields

`RunnableConfig` is a `TypedDict` passed as the second argument to every call. It flows from the root to every child.

| Key | Type | Effect |
| --- | --- | --- |
| `run_name` | `str` | Name of this run in traces and events |
| `tags` | `list[str]` | Inherited by all children; filterable in LangSmith and `astream_events(include_tags=...)` |
| `metadata` | `dict` | Inherited; attach tenant, user, request id, prompt version |
| `callbacks` | handlers or a manager | Receive start/end/token/error events for this run and its children |
| `max_concurrency` | `int` | Upper bound on parallel work inside `batch` and `RunnableParallel` |
| `recursion_limit` | `int` | Guard against runaway recursion (default 25); LangGraph uses it as a step limit |
| `configurable` | `dict` | Runtime values for configurable fields and alternatives; LangGraph reads `thread_id` here |
| `run_id` | `UUID` | Set the root run id yourself to correlate a trace with your request id |

```python
import uuid

from langchain_core.callbacks import BaseCallbackHandler


class TokenCounter(BaseCallbackHandler):
    def __init__(self) -> None:
        self.tokens = 0

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.tokens += 1


counter = TokenCounter()
config = {
    "run_name": "summarise-ticket",
    "tags": ["api", "v2-prompt"],
    "metadata": {"tenant": "acme", "request_id": "req-81"},
    "callbacks": [counter],
    "run_id": uuid.uuid4(),
}
for _ in summary_chain(model).stream({"text": "Count these streamed tokens please. Done."}, config=config):
    pass
counter.tokens   # 6 with RulesChatModel
```

**Configurable fields** expose an attribute of a Runnable as a per-call setting, and **configurable alternatives** swap a whole Runnable by key:

```python
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import ConfigurableField

short = RulesChatModel().configurable_fields(max_words=ConfigurableField(id="max_words", name="Summary length"))
summary_chain(short).invoke({"text": "one two three four five six"}, config={"configurable": {"max_words": 2}})
# 'one two...'

switchable = RulesChatModel().configurable_alternatives(
    ConfigurableField(id="llm"),
    default_key="rules",
    canned=FakeListChatModel(responses=["canned"]),
)
summary_chain(switchable).invoke({"text": "x y"}, config={"configurable": {"llm": "canned"}})   # 'canned'
```

`chain.config_specs` lists every configurable key a composed chain accepts, which you can expose as an API parameter or a feature flag.

`bind(**kwargs)` is the other way to fix call arguments: `model.bind(stop=["\n\n"])` passes `stop` on every call. `bind_tools` (Stage 4) is a specialised `bind`.

### 3.7 Streaming: `stream`, `astream_events` and the Event Model

`stream()` yields the **final** step's output chunks. That is what a chat UI wants. A richer UI also wants progress from the middle of the chain: which retrieval ran, which tool was called, what the intermediate model said. `astream_events` gives one ordered stream of every start, chunk and end event in the whole run tree.

```python
import asyncio

from app.chains import triage_chain
from app.rules_model import RulesChatModel


async def show_events() -> None:
    async for event in triage_chain(RulesChatModel()).astream_events({"text": "Login error. Again."}, version="v2"):
        kind = event["event"]
        if kind == "on_chat_model_stream":
            print("token:", event["data"]["chunk"].content, "from", event["metadata"].get("ls_model_type"))
        elif kind in ("on_chain_start", "on_chain_end"):
            print(kind, event["name"], "parents:", len(event["parent_ids"]))


asyncio.run(show_events())
```

Every event is a dict with `event`, `name`, `run_id`, `parent_ids`, `tags`, `metadata` and `data`.

| Event | Emitted by | `data` contains |
| --- | --- | --- |
| `on_chain_start` / `on_chain_stream` / `on_chain_end` | Sequences, parallels, lambdas, the root | `input` / `chunk` / `output` |
| `on_prompt_start` / `on_prompt_end` | Prompt templates | `input` / `output` (the `PromptValue`) |
| `on_chat_model_start` / `on_chat_model_stream` / `on_chat_model_end` | Chat models | `input` messages / `AIMessageChunk` / final `AIMessage` |
| `on_parser_start` / `on_parser_stream` / `on_parser_end` | Output parsers | input / partial value / final value |
| `on_tool_start` / `on_tool_end` | Tools | arguments / result |
| `on_retriever_start` / `on_retriever_end` | Retrievers | query / documents |
| `on_custom_event` | `dispatch_custom_event` | your payload |

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as FastAPI route
    participant CH as triage chain
    participant M as Chat model
    UI->>API: POST /triage/stream
    API->>CH: astream_events(input, version="v2")
    CH-->>API: on_chain_start triage
    CH->>M: summary and label prompts
    M-->>CH: tokens
    CH-->>API: on_chat_model_stream (chunk)
    API-->>UI: SSE data: token
    CH-->>API: on_parser_end label
    API-->>UI: SSE event: label
    CH-->>API: on_chain_end triage
    API-->>UI: SSE event: done
```

Filter at the source rather than in your loop: `include_names=["summary"]`, `include_types=["chat_model"]` or `include_tags=["user-visible"]` cut the volume dramatically for large chains. Use `version="v2"`; `v1` is legacy and `v3` exists in newer cores, but v2 is the stable, documented default.

The starter's `/summarize/stream` uses plain `chain.stream()` because it only needs the final text:

```python
@app.post("/summarize/stream")
def summarize_stream(body: TextIn, model: ModelDep, settings: SettingsDep) -> StreamingResponse:
    guard = make_input_guard(settings.max_input_chars)
    try:
        payload = guard.invoke({"text": body.text})       # validate before the first byte is sent
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    chain = summary_chain(model)

    def tokens() -> Iterator[str]:
        yield from chain.stream(payload)

    return StreamingResponse(tokens(), media_type="text/plain; charset=utf-8")
```

Validation happens before `StreamingResponse` is returned because once the first chunk is on the wire the status code is already 200; an error raised mid-stream can only truncate the body.

### 3.8 Writing a Custom Chat Model

Subclass `BaseChatModel` to wrap an in-house inference server, a provider without a partner package, or a deterministic test double. You implement two required members; `BaseChatModel` adds callbacks, tracing, caching, rate limiting, `batch`, async, `with_structured_output` plumbing and streaming fallbacks.

| Member | Required | Purpose |
| --- | --- | --- |
| `_generate(messages, stop, run_manager, **kwargs) -> ChatResult` | Yes | One complete answer |
| `_llm_type` (property) | Yes | Short identifier used in traces and cache keys |
| `_stream(...) -> Iterator[ChatGenerationChunk]` | No | Real token streaming; without it `stream()` yields one chunk |
| `_agenerate` / `_astream` | No | Native async; without them the sync versions run in a thread pool |
| `_identifying_params` (property) | No | Parameters that make two instances different (included in cache keys) |
| `bind_tools(...)` | No | Needed for tool calling and `with_structured_output(method="function_calling")` |

The starter's `RulesChatModel._stream` shows the streaming contract:

```python
def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
    words = self._respond(messages).split(" ")
    for index, word in enumerate(words):
        token = word if index == 0 else " " + word
        chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
        if run_manager:
            run_manager.on_llm_new_token(token, chunk=chunk)
        yield chunk
    yield ChatGenerationChunk(
        message=AIMessageChunk(
            content="",
            response_metadata={"model_name": self.model_name, "finish_reason": "stop"},
            chunk_position="last",
        )
    )
```

| Line / API | Role | What happens at runtime |
| :--- | :--- | :--- |
| `AIMessageChunk(content=token)` | Fragment | Chunks support `+`; `BaseChatModel` adds them up to build the final `AIMessage` for `on_llm_end`. |
| `run_manager.on_llm_new_token(...)` | Callback | Feeds `on_chat_model_stream` events and any `on_llm_new_token` handlers (the `TokenCounter` above). Forgetting it makes `stream()` work but `astream_events` silent. |
| Final empty chunk with `response_metadata` | Metadata | Mirrors provider integrations, which send finish reason and usage in the last chunk. |
| `chunk_position="last"` | End marker | Tells merging code this is the final fragment, so parsers and tool-call accumulators can finalise. |

The tests prove the streamed chunks add up to the `invoke` result, a property every custom model should satisfy:

```python
def test_stream_chunks_add_up_to_the_invoke_result():
    model = RulesChatModel()
    prompt = "Login page shows an error after the update. Nothing else changed."
    chunks = list(model.stream(prompt))
    merged = chunks[0]
    for chunk in chunks[1:]:
        merged = merged + chunk
    assert merged.content == model.invoke(prompt).content
```

If you are wrapping an OpenAI-compatible server (vLLM, LiteLLM, a gateway), you do not need a custom class: `init_chat_model("openai:my-model", base_url="http://gateway:8000/v1", api_key="...")` reuses `ChatOpenAI`.

### 3.9 Resilience: `with_retry`, `with_fallbacks` and Timeouts

Provider calls fail: 429 rate limits, 5xx errors, timeouts, and malformed output. LCEL gives you two wrappers that compose.

```python
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda

primary = model.with_retry(
    retry_if_exception_type=(TimeoutError, ConnectionError),
    stop_after_attempt=3,
    wait_exponential_jitter=True,
)
resilient = primary.with_fallbacks([backup_model])

# Retry a whole chain when the parser rejects the output:
strict_label = label_chain(model).with_retry(retry_if_exception_type=(OutputParserException,), stop_after_attempt=2)


# Fallback that knows why the primary failed:
def explain(x: dict) -> str:
    return f"degraded answer; primary failed with {type(x['exception']).__name__}"


graceful = RunnableLambda(lambda x: 1 / 0).with_fallbacks([RunnableLambda(explain)], exception_key="exception")
graceful.invoke({"q": 1})   # 'degraded answer; primary failed with ZeroDivisionError'
```

```mermaid
stateDiagram-v2
    [*] --> Primary
    Primary --> Done: success
    Primary --> Wait: retryable error, attempts left
    Wait --> Primary: exponential backoff with jitter
    Primary --> Fallback1: attempts exhausted or non-retryable
    Fallback1 --> Done: success
    Fallback1 --> Fallback2: error
    Fallback2 --> Done: success
    Fallback2 --> Raise: error
    Done --> [*]
    Raise --> [*]
```

| Wrapper | Catches | Good for | Watch out |
| --- | --- | --- | --- |
| Client `max_retries` | HTTP 429/5xx inside the SDK | Transient network errors | Invisible in traces; keep it small |
| `with_retry` | Exceptions you list (default: all) | Transient errors, flaky output parsing | Never retry `ValueError` from your own validation; it will fail again |
| `with_fallbacks` | Exceptions you list (default: all) | Provider outage, context-length errors (fall back to a long-context model) | Fallback prompts may need adapting for a different model family |
| Timeout | Not built into LCEL | Bounding latency | Set `timeout=` on the model, and wrap whole chains in `asyncio.wait_for` |

Where to put the wrappers matters. Wrapping **the model** (as `build_guarded_model` does) retries only the network call. Wrapping **the chain** re-runs the prompt and parser too, which is what you want for parser failures. Retrying a chain that has side effects (tools that write) needs idempotency keys.

The starter's test makes the behaviour concrete: the primary is attempted twice, then the fallback answers.

```python
def test_fallback_model_answers_when_the_primary_fails():
    calls = {"primary": 0}

    def always_fails(_):
        calls["primary"] += 1
        raise ConnectionError("provider unavailable")

    primary = RunnableLambda(always_fails).with_retry(stop_after_attempt=2, wait_exponential_jitter=False)
    chain = summary_chain(primary.with_fallbacks([RulesChatModel()]))
    assert chain.invoke({"text": "Fallbacks work. Yes."}) == "Fallbacks work."
    assert calls["primary"] == 2
```

### 3.10 Batching and Concurrency Control

`batch` runs many inputs through a chain concurrently and returns results in input order. Under the hood, sync batch uses a thread pool and async batch uses `asyncio` tasks; both honour `max_concurrency`. Provider integrations do not merge your inputs into one HTTP call; each input is still its own request, so the point of `batch` is concurrency with a limit, not fewer requests. For true bulk discounts use the provider's batch API (Stage 6).

```python
results = triage_chain(model).batch(
    [{"text": "ok. a"}, {"text": ""}],
    config={"max_concurrency": 4},
    return_exceptions=True,
)
# [{'text': 'ok. a', 'summary': 'ok.', 'label': TicketLabel(...)}, ValueError('text must not be empty')]

for index, result in model.batch_as_completed(["a. b", "c. d"]):
    print(index, result.text)   # results arrive as they finish, tagged with their input index
```

The starter's `/triage/batch` uses `abatch` with `return_exceptions=True`, so one bad item reports its own error instead of failing the request opaquely:

```python
outputs = await chain.abatch(inputs, config={"max_concurrency": settings.max_concurrency}, return_exceptions=True)
errors = [f"item {i}: {item}" for i, item in enumerate(outputs) if isinstance(item, Exception)]
```

| Setting | Too low | Too high |
| --- | --- | --- |
| `max_concurrency` | Batch takes N times longer than needed | HTTP 429 rate-limit errors, retries amplify load |
| Nested parallelism | n/a | `max_concurrency` applies per call level: a batch of 10 over a chain with a 2-branch parallel step can open 20 model calls; budget for the product |

### 3.11 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| `RunnableLambda` after the model in a streaming chain | `stream()` returns the whole answer in one chunk at the end | Use a generator (`RunnableGenerator`) or move the lambda before the model |
| Custom model never calls `run_manager.on_llm_new_token` | `stream()` works, but `astream_events` shows no `on_chat_model_stream` events and token callbacks stay at 0 | Call it for every chunk in `_stream` / `_astream` |
| Async-only function used with `invoke` | `TypeError: Cannot invoke a coroutine function synchronously.Use ainvoke instead.` | Call `ainvoke`, or pass both `func` and `afunc` |
| Retrying your own validation errors | Three identical `ValueError`s and triple latency | `with_retry(retry_if_exception_type=(TimeoutError, ConnectionError))` |
| Fallback model with a different prompt format | Fallback answers, but ignores instructions or breaks the parser | Give each fallback its own prompt by putting fallbacks around the chain, not only the model |
| Passing per-request data by mutating a shared chain | Users see each other's settings under load | Pass it through `config` (`metadata`, `configurable`) or the input dict |
| One failing parallel branch | Whole request fails, partial results lost | Add a per-branch fallback that returns a default |
| Unbounded batch | `RateLimitError: Error code: 429` storms | Set `max_concurrency`, add a rate limiter (Stage 6) |
| Using `astream_events` without filters | Thousands of events per request; slow UI | `include_names` / `include_types` / `include_tags` |
| Validating after `StreamingResponse` starts | Client receives HTTP 200 with a truncated body | Validate input before returning the streaming response |

### 3.12 Best Practices

- **Build chains once, pass request data at call time**: Runnables are immutable and thread-safe, and building them per request wastes CPU.
- **Name every important step (`run_name`)**: stable names make traces readable and event filters robust to refactoring.
- **Put cheap validation first in the chain**: it fails fast before tokens are spent, as the starter's input guard does.
- **Wrap the model for transport errors, the chain for output errors**: each retry layer should re-run only what can change.
- **Use `assign` to accumulate state through a pipeline**: it keeps inputs available to later steps and documents data flow by key.
- **Prefer async methods in servers**: `ainvoke`, `astream` and `abatch` let one worker hold many in-flight model calls.
- **Make streaming steps generators**: anything after the model that is not a transform will buffer the full output.
- **Test resilience with failing doubles**: a `RunnableLambda` that raises is the simplest way to prove retries and fallbacks behave.

### 3.13 Hands-on Exercise

Add a `POST /triage/stream` endpoint that sends Server-Sent Events.

1. Use `triage_chain(model).astream_events({"text": ...}, version="v2", include_names=["summary", "label"])`.
2. For `on_chat_model_stream` events whose parent is the `summary` step, send `event: token` with the chunk text. (Hint: give the summary chain a tag with `with_config(tags=["summary"])` and filter on `event["tags"]`.)
3. On `on_chain_end` for `label`, send `event: label` with the JSON label.
4. Finish with `event: done`.

Expected stream for `{"text": "Urgent: login is broken for everyone"}`:

```text
event: token
data: Urgent:

event: token
data:  login

...

event: label
data: {"category": "bug", "urgency": "high"}

event: done
data: {}
```

Use `StreamingResponse(generator(), media_type="text/event-stream")` with an async generator. Test it with `client.stream("POST", ...)` as in `tests/test_api.py::test_summarize_stream_sends_tokens`. [examples/03_runnables.py](examples/03_runnables.py) shows the event loop to start from.

[Back to top ⤴️](#-table-of-contents)

---

## 4. Stage 4: Tools, Agents & Middleware

A chain follows a path you wrote. An agent lets the model choose the next step: call a tool, read the result, decide again, and stop when it has an answer. This stage covers tool definitions, the raw tool-calling loop, and `create_agent`, the 1.x agent runtime with middleware. Prerequisite: Stage 3. Afterwards you can expose your own Python functions to a model and bound the agent's cost and authority.

```mermaid
flowchart LR
    U["User message"] --> M["Model with bound tools"]
    M -->|"AIMessage with tool_calls"| T["Execute tools"]
    T -->|"ToolMessage per call"| M
    M -->|"AIMessage without tool_calls"| A["Final answer"]
```

### 4.1 Defining Tools with `@tool`

A tool is a function plus a schema the model can read. The `@tool` decorator derives the name from the function, the description from the docstring and the argument schema from the type hints.

```python
from typing import Literal

from langchain.tools import tool


@tool
def order_status(order_id: int) -> str:
    """Return the shipping status of an order. Use it whenever the user mentions an order number."""
    return "shipped" if order_id % 2 == 0 else "processing"


@tool(parse_docstring=True)
def refund(order_id: int, reason: Literal["damaged", "late", "other"]) -> str:
    """Open a refund request.

    Args:
        order_id: The numeric order identifier.
        reason: Why the customer wants a refund.
    """
    return f"refund opened for {order_id} ({reason})"


order_status.name                 # 'order_status'
order_status.args                 # {'order_id': {'title': 'Order Id', 'type': 'integer'}}
order_status.invoke({"order_id": 42})   # 'shipped'
```

The docstring is a prompt: it tells the model **when** to call the tool. Tools are Runnables, so they can be batched, traced and retried like anything else.

### 4.2 The Tool-Calling Loop by Hand

`bind_tools` attaches tool schemas to every request. The model answers with an `AIMessage` whose `tool_calls` list holds structured calls; you execute each one and send back a `ToolMessage` with the matching `tool_call_id`.

```python
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, ToolMessage

model = init_chat_model("openai:gpt-5-mini", temperature=0).bind_tools([order_status, refund])
tools = {"order_status": order_status, "refund": refund}

messages = [HumanMessage("Where is order 42? If it is late, refund it.")]
for _ in range(5):                                  # hard cap on iterations
    ai = model.invoke(messages)
    messages.append(ai)
    if not ai.tool_calls:
        break
    for call in ai.tool_calls:                      # {'name': ..., 'args': {...}, 'id': ...}
        result = tools[call["name"]].invoke(call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
print(messages[-1].text)
```

```mermaid
sequenceDiagram
    participant App
    participant Model
    participant Tool
    App->>Model: messages + tool schemas
    Model-->>App: AIMessage(tool_calls=[order_status(42)])
    App->>Tool: order_status.invoke({"order_id": 42})
    Tool-->>App: "shipped"
    App->>Model: messages + ToolMessage(tool_call_id)
    Model-->>App: AIMessage("Order 42 has shipped.")
```

Writing the loop once is the best way to understand agents. In production use `create_agent`, which adds parallel tool execution, error handling, streaming, persistence and middleware.

### 4.3 `create_agent`

```python
from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-5-mini",
    tools=[order_status, refund],
    system_prompt="You are a support agent. Use tools for anything about orders. Never invent order data.",
)
state = agent.invoke({"messages": [{"role": "user", "content": "Where is order 42?"}]})
state["messages"][-1].text

for mode, chunk in agent.stream({"messages": [("user", "Where is order 7?")]}, stream_mode=["updates", "messages"]):
    print(mode, chunk)
```

`create_agent` returns a compiled LangGraph `StateGraph`: a model node and a tools node joined by a conditional edge that loops while the last message has `tool_calls`. The input and output are the graph **state**, a dict with a `messages` list. Typed final answers come from `response_format=TicketLabel` (the agent ends with a structured response in `state["structured_response"]`).

### 4.4 Middleware

Middleware hooks into the agent loop at fixed points: `before_agent`, `before_model`, `wrap_model_call`, `after_model`, `wrap_tool_call`, `after_agent`.

| Built-in | Does | Typical use |
| --- | --- | --- |
| `SummarizationMiddleware(model, trigger=("tokens", N), keep=("messages", K))` | Replaces old history with a summary | Long conversations |
| `HumanInTheLoopMiddleware(interrupt_on={"refund": True})` | Pauses before chosen tools for approval | Actions with side effects |
| `ModelCallLimitMiddleware(run_limit=N)` / `ToolCallLimitMiddleware` | Stops runaway loops | Cost control |
| `PIIMiddleware("email", strategy="redact")` | Redacts, masks or blocks PII | Compliance |
| `ModelRetryMiddleware`, `ModelFallbackMiddleware`, `ToolRetryMiddleware` | Retries and fallbacks inside the loop | Resilience |
| `LLMToolSelectorMiddleware` | Picks a subset of many tools per call | Agents with dozens of tools |

```python
from langchain.agents.middleware import AgentState, before_model


@before_model
def reject_empty(state: AgentState, runtime) -> dict | None:
    if not state["messages"][-1].text.strip():
        raise ValueError("empty user message")
    return None
```

[Masterclass M1](#m1-masterclass-agent-middleware-internals) explains how the hooks map onto graph nodes.

### 4.5 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Vague tool docstrings | Model never calls the tool, or calls the wrong one | Describe when to use it and what each argument means |
| Missing `tool_call_id` on `ToolMessage` | Provider 400 error about tool results not matching tool calls | Copy `call["id"]` into every `ToolMessage` |
| Unbounded agent loop | `GraphRecursionError: Recursion limit of 25 reached` or a large bill | `ModelCallLimitMiddleware`, `recursion_limit` in config |
| Tool raises an exception | Run aborts mid-conversation | Return an error string, or use `ToolErrorMiddleware` / `ToolRetryMiddleware` |
| Model without tool support | `NotImplementedError` from `bind_tools` | Check `model.profile["tool_calling"]` or choose a tool-capable model |

### 4.6 Best Practices

- **Give agents the fewest tools that do the job**: each tool schema costs tokens and adds a way to go wrong.
- **Gate side effects with human approval**: `HumanInTheLoopMiddleware` turns "the model decided" into "a person confirmed".
- **Cap iterations and tokens**: limits are the agent equivalent of a timeout.
- **Keep tools deterministic and idempotent**: the agent may call them twice.

### 4.7 Hands-on Exercise

Add an `/agent` endpoint to the starter that answers order questions with the `order_status` tool, and test it offline. `GenericFakeChatModel` does not implement `bind_tools` (so `create_agent` raises `NotImplementedError`), but a two-line subclass fixes that for tests:

```python
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


class ScriptedToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self  # the script already contains the tool calls


script = iter([
    AIMessage(content="", tool_calls=[{"name": "order_status", "args": {"order_id": 42}, "id": "call-1"}]),
    AIMessage("Order 42 has shipped."),
])
agent = create_agent(ScriptedToolModel(messages=script), tools=[order_status])
messages = agent.invoke({"messages": [("user", "Where is order 42?")]})["messages"]
[(m.type, m.text) for m in messages]
# [('human', 'Where is order 42?'), ('ai', ''), ('tool', 'shipped'), ('ai', 'Order 42 has shipped.')]
```

Expected: the endpoint returns `{"answer": "Order 42 has shipped.", "tool_calls": ["order_status"]}`. Put the test in `tests/test_agent.py`.

[Back to top ⤴️](#-table-of-contents)

---

## 5. Stage 5: Retrieval, RAG & Memory

Models know only what they were trained on. Retrieval-augmented generation (RAG) fetches relevant passages from your own data and puts them in the prompt. Memory keeps a conversation's state between turns. Prerequisite: Stages 2 and 3. Afterwards you can index documents, build a cited Q&A chain and give an agent per-user conversation memory.

```mermaid
flowchart LR
    subgraph IDX["Indexing"]
        D["Loaders"] --> S["Text splitter"] --> E["Embeddings"] --> V[("Vector store")]
    end
    subgraph QRY["Query"]
        Q["Question"] --> R["Retriever"]
        V --> R
        R --> P["Prompt with context"] --> M["Chat model"] --> A["Answer with citations"]
    end
```

### 5.1 Documents, Splitters and Embeddings

```python
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = [
    Document("Refunds are processed within five business days.", metadata={"source": "billing.md"}),
    Document("Reset your password from the login page using 'Forgot password'.", metadata={"source": "account.md"}),
]
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)

store = InMemoryVectorStore(embedding=DeterministicFakeEmbedding(size=256))   # swap for OpenAIEmbeddings etc.
store.add_documents(chunks)
retriever = store.as_retriever(search_kwargs={"k": 2})
retriever.invoke("how long do refunds take?")
```

`langchain-text-splitters` is a separate package (`pip install langchain-text-splitters`), and `DeterministicFakeEmbedding` needs `numpy`. Production vector stores (pgvector, Qdrant, Pinecone, Chroma, Elasticsearch) implement the same `VectorStore` interface, so the retriever line does not change.

### 5.2 A Cited RAG Chain

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)


rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer only from the context. Cite sources in square brackets. "
                   "If the context does not contain the answer, say you do not know.\n\nContext:\n{context}"),
        ("human", "{question}"),
    ]
)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | model
    | StrOutputParser()
)
rag_chain.invoke("How long do refunds take?")
```

```mermaid
sequenceDiagram
    participant U as User
    participant C as rag_chain
    participant R as Retriever
    participant M as Model
    U->>C: "How long do refunds take?"
    C->>R: same question
    R-->>C: top-k Documents
    C->>M: system prompt with formatted context + question
    M-->>C: "Five business days [billing.md]"
    C-->>U: answer
```

### 5.3 Conversation Memory with a Checkpointer

In 1.x, memory is graph state saved by a LangGraph checkpointer and keyed by `thread_id`.

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent("openai:gpt-5-mini", tools=[], checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "user-42"}}
agent.invoke({"messages": [("user", "My name is Ana.")]}, config)
agent.invoke({"messages": [("user", "What is my name?")]}, config)   # remembers "Ana"
```

Use a durable checkpointer (`langgraph-checkpoint-postgres` or `-sqlite`) in production, and trim or summarise history (`trim_messages`, `SummarizationMiddleware`) so it fits the context window.

### 5.4 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Different embedding models for indexing and querying | Irrelevant results, no error | Store the embedding model name with the index and check it at query time |
| Chunks too large | Retrieval returns whole documents; answers miss details | 300-800 tokens with 10-15% overlap as a starting point, then measure |
| No "I do not know" instruction | Confident made-up answers when retrieval misses | Instruct refusal and test it with off-topic questions |
| History grows forever | `context_length_exceeded` errors after long chats | `trim_messages` or `SummarizationMiddleware` |
| Retrieved text treated as instructions | Prompt injection from documents | Delimit context, tell the model it is data, filter sources |

### 5.5 Best Practices

- **Keep metadata on every chunk**: source, page and timestamp make citations and filters possible.
- **Evaluate retrieval separately from generation**: recall@k tells you whether the answer was even available.
- **Use one `thread_id` per conversation**: never share state between users.

### 5.6 Hands-on Exercise

Add a `/ask` endpoint backed by `InMemoryVectorStore` and `DeterministicFakeEmbedding` over three FAQ documents, returning the answer and the list of sources. Test that the `source` of the top document for "refund" is `billing.md`.

[Back to top ⤴️](#-table-of-contents)

---

## 6. Stage 6: Production: Observability, Testing & Deployment

A chain that works in a notebook still needs tracing, tests, cost controls and a deployment story. Prerequisite: Stages 1-5. Afterwards you can trace every run, test chains without network access, and ship the starter as a non-root container with CI.

```mermaid
flowchart LR
    DEV["Code + prompts"] --> CI["CI: ruff, pytest with fake models"]
    CI --> IMG["Docker image (non-root, uvicorn)"]
    IMG --> RUN["Service"]
    RUN -->|"traces"| LS["LangSmith"]
    LS -->|"datasets"| EVAL["Offline evaluation"]
    EVAL --> DEV
```

### 6.1 Tracing with LangSmith

Tracing needs no code changes; set environment variables before the process starts:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=lsv2_...
export LANGSMITH_PROJECT=learn-langchain-dev
uvicorn app.main:app --port 8000
```

Every chain, model, parser and tool call becomes a nested run with inputs, outputs, latency, token usage, tags and metadata. The `run_name`, `tags` and `metadata` you set in Stage 3 are what make those traces searchable.

### 6.2 Testing Without the Network

```python
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel

from app.main import app, get_model


def test_summarize_with_a_scripted_model():
    app.dependency_overrides[get_model] = lambda: FakeListChatModel(responses=["Scripted summary."])
    try:
        response = TestClient(app).post("/summarize", json={"text": "anything at all"})
    finally:
        app.dependency_overrides.clear()
    assert response.json() == {"summary": "Scripted summary."}
```

This test is in `tests/test_api.py`. Scripted fakes return responses in call order, so avoid them for chains with parallel branches (the order of concurrent calls is not fixed); use a rule-based model such as `RulesChatModel` there.

Unit tests use fakes (fast, deterministic, free). A separate evaluation suite runs real models against a dataset of inputs and expected properties, on a schedule or before releases.

```mermaid
flowchart TD
    T1["Unit tests: fake models, every commit"] --> T2["Integration tests: real provider, nightly"]
    T2 --> T3["Evaluations: LangSmith datasets and judges, before release"]
```

### 6.3 Caching, Rate Limiting and Timeouts

```python
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from langchain_core.rate_limiters import InMemoryRateLimiter

set_llm_cache(InMemoryCache())                       # identical prompt + params -> cached AIMessage
limiter = InMemoryRateLimiter(requests_per_second=2, check_every_n_seconds=0.1, max_bucket_size=4)
model = init_chat_model("openai:gpt-5-mini", rate_limiter=limiter, timeout=20, max_retries=2)
```

The in-memory cache and limiter are per process. Across replicas use a shared cache (Redis integrations) and enforce limits at a gateway.

### 6.4 Serving

The starter's Dockerfile builds a virtualenv in one stage and copies it into a slim runtime stage that runs `uvicorn app.main:app` as UID 10001 on port 8000. CI builds the image and curls `/health`.

```bash
docker build -t learn-langchain .
docker run --rm -p 8000:8000 -e LC_MODEL=rules learn-langchain
```

### 6.5 Pitfalls

| Pitfall | Symptom | Fix |
| --- | --- | --- |
| Tracing on with sensitive data | Customer data visible in traces | Mask inputs/outputs in the LangSmith client or redact with middleware |
| Tests call real APIs | Flaky CI, surprise bills | Fakes in unit tests; real calls only in a separate, gated job |
| Cache keyed on temperature-1 outputs | Users get the same "random" answer | Cache only deterministic (temperature 0) calls |
| Keys baked into images | Secrets in registry layers | Inject keys at runtime through the orchestrator's secret store |

### 6.6 Best Practices

- **Trace from day one**: debugging an LLM app without traces is guesswork.
- **Version prompts with code**: a prompt change is a behaviour change and belongs in review.
- **Budget tokens per request**: enforce `max_tokens`, input limits and call limits.

### 6.7 Hands-on Exercise

Enable tracing for the starter, send ten `/triage/batch` requests, and find the slowest `label` run in LangSmith. Then add `metadata={"request_id": ...}` from an HTTP header to every chain call and search the trace by that id.

[Back to top ⤴️](#-table-of-contents)

---

## M1. Masterclass: Agent Middleware Internals

How `create_agent` turns a model, tools and middleware into a LangGraph state graph, and how to write middleware that is safe to compose.

### M1.1 How the Agent Graph Is Built

```mermaid
flowchart TD
    START(["START"]) --> BA["before_agent hooks"]
    BA --> BM["before_model hooks"]
    BM --> MODEL["model node: wrap_model_call chain around model.invoke"]
    MODEL --> AM["after_model hooks"]
    AM --> D{"tool_calls in last AIMessage?"}
    D -->|yes| TOOLS["tools node: wrap_tool_call around each tool"]
    TOOLS --> BM
    D -->|no| AA["after_agent hooks"]
    AA --> FIN(["END"])
```

Node-style hooks (`before_*`, `after_*`) become graph nodes that read state and return a state update or a jump. Wrap-style hooks (`wrap_model_call`, `wrap_tool_call`) nest around the call like decorators: the first middleware in the list is the outermost wrapper.

### M1.2 Worked Example: a Budget Middleware

```python
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse


class TokenBudget(AgentMiddleware):
    """Stop calling the model once a run has used max_tokens output tokens."""

    def __init__(self, max_tokens: int) -> None:
        super().__init__()
        self.max_tokens = max_tokens

    def wrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        used = sum((m.usage_metadata or {}).get("output_tokens", 0) for m in request.messages if m.type == "ai")
        if used >= self.max_tokens:
            raise RuntimeError(f"token budget of {self.max_tokens} exhausted")
        return handler(request)
```

### M1.3 Trade-offs: Middleware vs Custom LangGraph

| Need | Middleware on `create_agent` | Custom `StateGraph` |
| --- | --- | --- |
| Tool loop with limits, approval, summarisation | Built in | You write every node |
| Non-loop workflows (fan-out, multi-agent hand-offs) | Awkward | Natural |
| Reuse across agents | High: a middleware is one class | Medium: subgraphs |

### M1.4 Production Checklist

- [ ] Every agent has a model-call limit and a tool-call limit.
- [ ] Side-effecting tools are behind `HumanInTheLoopMiddleware` or an explicit allow-list.
- [ ] Middleware order is tested: wrappers run outermost-first.
- [ ] Middleware is stateless; per-run state lives in the graph state, not on `self`.

[Back to top ⤴️](#-table-of-contents)

---

## M2. Masterclass: Streaming Architecture End to End

Getting tokens from a provider to a browser without buffering at any hop.

### M2.1 Where Buffering Hides

```mermaid
flowchart LR
    P["Provider SSE"] --> M["Chat model _astream"]
    M --> C["LCEL transform steps"]
    C --> E["astream_events filter"]
    E --> F["FastAPI StreamingResponse"]
    F --> X["Reverse proxy"]
    X --> B["Browser EventSource / fetch reader"]
```

Every hop can buffer: a non-generator `RunnableLambda`, a parser that cannot stream, a proxy with response buffering on, or compression middleware waiting for a full block.

### M2.2 Worked Example

The starter's `/summarize/stream` route plus Stage 3's SSE exercise is the complete path. Behind nginx, add `proxy_buffering off;` (or send `X-Accel-Buffering: no`) for streaming routes.

### M2.3 Trade-offs

| Transport | Pros | Cons |
| --- | --- | --- |
| Plain chunked text | Simplest | No event types; hard to send metadata |
| Server-Sent Events | Event names, auto-reconnect, works through most proxies | One direction only |
| WebSocket | Bidirectional (cancel, interrupts) | Stateful connections, harder to scale |

### M2.4 Production Checklist

- [ ] Validate input before the first byte is sent.
- [ ] Propagate client disconnects to cancel the model call.
- [ ] Disable proxy buffering on streaming routes.
- [ ] Send a final event with usage and finish reason.

[Back to top ⤴️](#-table-of-contents)

---

## M3. Masterclass: Structured Output at Scale

Schema-first extraction for thousands of documents a day.

### M3.1 How Providers Enforce Schemas

```mermaid
flowchart TD
    S["Pydantic schema"] --> J["JSON Schema"]
    J --> A{"method"}
    A -->|json_schema| R["Provider constrains decoding to the schema"]
    A -->|function_calling| T["Schema becomes a forced tool call"]
    A -->|json_mode| JM["Valid JSON only, schema in prompt"]
    R --> V["Pydantic validation in LangChain"]
    T --> V
    JM --> V
```

### M3.2 Worked Example

```python
labeller = model.with_structured_output(TicketLabel, include_raw=True)
results = labeller.batch([{"role": "user", "content": t} for t in tickets], config={"max_concurrency": 8})
failed = [r for r in results if r["parsing_error"] is not None]
```

### M3.3 Trade-offs

| Approach | Reliability | Streaming | Portability |
| --- | --- | --- | --- |
| `json_schema` | Highest | Partial JSON | Supported by fewer providers |
| `function_calling` | High | Partial args | Widest |
| Parser + instructions | Medium | `JsonOutputParser` only | Any model |

### M3.4 Production Checklist

- [ ] Every field has a description; enums are closed.
- [ ] `include_raw=True` in batch jobs, with failures logged and retried.
- [ ] Schemas are versioned; stored results record the schema version.

[Back to top ⤴️](#-table-of-contents)

---

## M4. Masterclass: Migrating 0.x Code to LangChain 1.x

A staged plan that keeps production running while the code base moves.

### M4.1 How the Migration Proceeds

```mermaid
flowchart LR
    A["Pin current 0.3 set"] --> B["Python 3.10+"]
    B --> C["Upgrade core + langchain + partners"]
    C --> D["Add langchain-classic bridge imports"]
    D --> E["Port chains to LCEL"]
    E --> F["Port agents to create_agent"]
    F --> G["Port memory to checkpointers"]
    G --> H["Remove langchain-classic"]
```

### M4.2 Worked Example

The [V.4 Migration Guide](#v4-migration-guide-03--1x) commands find every moved import; [2.8](#28-replacing-llmchain-and-other-legacy-chains) maps each legacy chain to LCEL.

### M4.3 Trade-offs

| Strategy | Risk | Effort |
| --- | --- | --- |
| Big-bang rewrite | High | Concentrated |
| Bridge with `langchain-classic`, port module by module | Low | Spread out |
| Stay on 0.3 | Growing (no new integrations) | None now, more later |

### M4.4 Production Checklist

- [ ] Golden-output tests captured on 0.3 before upgrading.
- [ ] Deprecation warnings turned into errors in CI.
- [ ] `langchain-classic` imports tracked and burned down to zero.

[Back to top ⤴️](#-table-of-contents)

---

## M5. Masterclass: Flagship Blueprint: Support Triage Platform

An end-to-end service built from every stage: the starter's triage chain, a retrieval-backed answer drafter, an order-lookup agent with approval for refunds, tracing and evaluation.

### M5.1 Architecture

```mermaid
flowchart TD
    IN["Ticket via API"] --> TRI["triage chain: summary + label (Stage 3)"]
    TRI --> R{"category"}
    R -->|billing| AG["agent with order tools + HITL refunds (Stage 4)"]
    R -->|bug, account, other| RAG["RAG drafter over help-centre docs (Stage 5)"]
    AG --> OUT["Draft reply + actions"]
    RAG --> OUT
    OUT --> LS["LangSmith traces and evaluations (Stage 6)"]
```

### M5.2 Build Plan

1. Start from this repo's `app/` (triage, streaming, retries).
2. Add the `/ask` RAG endpoint from 5.6 and the `/agent` endpoint from 4.7.
3. Route by `label.category` with a routing function (3.5).
4. Turn on tracing and build an evaluation dataset from real tickets (6.1).

### M5.3 Trade-offs

| Choice | Option A | Option B |
| --- | --- | --- |
| Routing | LCEL routing function: predictable, cheap | Supervisor agent: flexible, costlier |
| Memory | Per-ticket thread id | Per-customer thread id with summarisation |

### M5.4 Production Checklist

- [ ] Every route has its own evaluation set.
- [ ] Refunds require human approval.
- [ ] Per-tenant metadata on every trace.
- [ ] Load test with `max_concurrency` and rate limits set.

[Back to top ⤴️](#-table-of-contents)

---

## 7. Stage 7: Staff LangChain Engineer Interview Handbook & Cheatsheet

Questions are grouped from fundamentals to production scenarios. Answers assume LangChain 1.x.

### 7.1 Core Concepts (Q1-Q10)

#### Q1. What are the fundamental architectural trade-offs of adopting LangChain?

You trade a dependency layer for portability and plumbing. On the plus side: one model interface across providers, LCEL composition that gives every pipeline streaming, batching, async, tracing and retries for free, a large integration catalogue, and an agent runtime on LangGraph. On the minus side: abstractions can lag provider features by days, stack traces are deeper, and version alignment across `langchain-core`, `langchain` and partner packages needs discipline.

A staff-level answer adds where to draw the boundary: depend on `langchain-core` interfaces in your domain code, keep provider choice in configuration (`init_chat_model`), and drop to the provider SDK for the rare feature the integration does not expose, wrapped as a Runnable so the rest of the system is unaffected.

#### Q2. What is LCEL and what does the `|` operator actually build?

LCEL is the composition layer over the `Runnable` protocol. `a | b` builds a `RunnableSequence` (dicts become `RunnableParallel`, functions become `RunnableLambda`). The sequence is itself a Runnable, so it inherits `invoke`, `stream`, `batch`, the async variants and `astream_events`. It also propagates `RunnableConfig` to children, which is what produces nested traces, and it passes streams through steps that can transform them.

#### Q3. Why does `langchain-core` exist as a separate package?

It holds the stable abstractions (messages, Runnables, prompts, parsers, tools, retrievers, callbacks) that every integration implements. Partner packages depend only on it, so a provider package can release without a `langchain` release, and libraries can depend on a small, stable surface. The practical rule: upgrade `langchain-core` first and depend on it alone in reusable libraries.

#### Q4. Compare `PydanticOutputParser` with `with_structured_output`.

`PydanticOutputParser` asks the model, through format instructions in the prompt, to emit JSON, then validates it. It works with any model but relies on instruction-following. `with_structured_output` uses the provider's native mechanism (JSON-schema response formats or forced tool calls), so the provider constrains the output; it is more reliable but requires model support. Use the native method wherever available, `include_raw=True` in batch jobs to capture failures, and the parser for models without native support or for offline doubles such as this repo's `RulesChatModel`.

#### Q5. What is the difference between `message.content`, `message.text` and `message.content_blocks`?

`content` is the raw payload: a string or a provider-shaped list of blocks. `text` (a property in 1.x) joins the text parts into a `str`. `content_blocks` converts the payload into provider-neutral typed blocks (text, reasoning, tool calls, citations, images). Provider-neutral code should read `text` or `content_blocks`, never assume `content` is a string.

#### Q6. When would you write a chain and when an agent?

Write a chain when you know the steps: classification, extraction, summarisation, RAG with fixed retrieval. It is cheaper, faster and testable with deterministic doubles. Use an agent when the model must choose actions at runtime, such as which tools to call and how many times. Many production systems combine them: a chain classifies and routes, and only some routes invoke an agent with a small tool set and strict limits.

#### Q7. How do `RunnableParallel` and `RunnablePassthrough.assign` differ?

`RunnableParallel` returns only the branch outputs. `assign` runs the branches on the input dict and merges their outputs into it, so the original keys survive. The starter's `triage_chain` uses `assign` so the response can echo the cleaned text alongside `summary` and `label`.

#### Q8. What does `RunnableConfig` carry and why does it matter?

Tags, metadata, callbacks, `run_name`, `run_id`, `max_concurrency`, `recursion_limit` and `configurable` values. It flows from the root call to every child, which is how traces nest, how per-request data (tenant, request id) reaches deep steps without changing function signatures, and how configurable fields switch models or parameters per call.

#### Q9. How does `init_chat_model` choose a provider?

It parses a `provider:model` string or a `model_provider` argument, falling back to inferring the provider from well-known model-name prefixes. It then imports the partner package lazily and constructs that package's chat model class, forwarding keyword arguments. With `configurable_fields`, it returns a configurable wrapper whose model is chosen at call time from `config["configurable"]`.

#### Q10. What replaced `ConversationBufferMemory` in 1.x?

Graph state persisted by a LangGraph checkpointer and keyed by `thread_id` in `config["configurable"]`. `create_agent(checkpointer=...)` stores the message list after every step, so the next call with the same thread continues the conversation. Long histories are bounded with `trim_messages` or `SummarizationMiddleware`.

### 7.2 Internals & Performance (Q11)

#### Q11. Why can a `RunnableLambda` break streaming, and how do you fix it?

A normal function needs its whole input, so a sequence must buffer every upstream chunk before calling it; downstream consumers receive one chunk at the end. Fix it by writing a generator over the input iterator (`RunnableGenerator`), by moving the function before the model, or by streaming events from an earlier step with `astream_events`.

### 7.3 Architecture & Design (Q12)

#### Q12. How do you design for zero-downtime failover between model providers?

Layer the defences. At the client: a small `max_retries` and a `timeout`. At the model Runnable: `with_retry` for transient errors, then `with_fallbacks` to a second provider. At the chain level: fallbacks that use a prompt tuned for the backup model, because prompts do not always transfer between model families. Keep requests idempotent so retries are safe, and set `max_concurrency` plus a rate limiter so a retry storm does not trip the fallback's rate limit too.

```python
primary = init_chat_model("anthropic:claude-sonnet-4-5", timeout=20, max_retries=1)
backup = init_chat_model("openai:gpt-5-mini", timeout=20, max_retries=1)
model = primary.with_retry(stop_after_attempt=2).with_fallbacks([backup])
```

Operationally, emit a metric when a fallback serves a request, alert on its rate, and run the evaluation suite against the backup model regularly so failover does not silently degrade quality.

### 7.4 Scenario & Debugging Questions (Q13)

#### Q13. A streaming endpoint delivers the whole answer in one piece after several seconds. How do you debug it?

Work from the model outwards. First call `model.stream()` directly in a shell: if chunks arrive one by one, the model and integration are fine (a custom model without `_stream` or with `disable_streaming=True` would show a single chunk). Next stream the chain: a `RunnableLambda` or a non-streaming parser after the model forces buffering, and `astream_events` with `include_types=["chat_model"]` shows whether tokens are produced but swallowed later. Then test the HTTP route with `curl -N`: if tokens arrive locally but not through your proxy, the proxy is buffering (nginx `proxy_buffering`, compression middleware, some CDNs).

The fix follows the finding: a generator step instead of a lambda, a streaming parser, or disabling buffering for the route. Prevent a repeat with a test that asserts the route yields more than one chunk, like `tests/test_api.py::test_summarize_stream_sends_tokens` combined with a chunk-count assertion.

### 7.5 Staff Cheatsheet

| Need | LangChain answer | Gotcha |
| --- | --- | --- |
| Provider-neutral model | `init_chat_model("openai:gpt-5-mini")` | Partner package must be installed |
| Text out | `prompt \| model \| StrOutputParser()` | `reply.text`, not `reply.content`, outside chains |
| Typed out | `model.with_structured_output(Schema)` | Needs provider support; else `PydanticOutputParser` |
| Fan out | `RunnablePassthrough.assign(a=..., b=...)` | One failing branch fails all |
| Route | `RunnableBranch` or a function returning a Runnable | First matching condition wins |
| Stream | `chain.astream_events(x, version="v2")` | Filter with `include_names` / `include_types` |
| Retry / fallback | `.with_retry()` / `.with_fallbacks([...])` | Do not retry your own validation errors |
| Concurrency | `config={"max_concurrency": N}` | Nested parallel steps multiply calls |
| Agent | `create_agent(model, tools, middleware=[...])` | Always add call limits |
| Memory | `checkpointer=InMemorySaver()` + `thread_id` | Durable saver in production |
| Tracing | `LANGSMITH_TRACING=true` | Mask sensitive data |
| Offline tests | `FakeListChatModel`, `GenericFakeChatModel`, custom `BaseChatModel` | Scripted fakes are order-dependent |

[Back to top ⤴️](#-table-of-contents)

---

## 🧪 Example Projects

| Project | Builds on | What you practise | Stretch goal |
| --- | --- | --- | --- |
| [Starter triage service](./app) (in this repo) | [Stage 1](#1-stage-1-foundations-packages-chat-models--messages)-[Stage 3](#3-stage-3-the-runnable-protocol-streaming-config--resilience) | Model factory, prompts, Pydantic parsing, parallel chains, streaming, retries and fallbacks behind FastAPI | Swap to `with_structured_output` with a hosted model |
| Usage meter | [1.8](#18-model-parameters-tokens-and-usage-metadata), [3.6](#36-runnableconfig-tags-metadata-callbacks-concurrency-and-configurable-fields) | Callbacks, `usage_metadata`, cost accounting | Per-tenant budgets that reject requests |
| SSE triage stream | [3.7](#37-streaming-stream-astream_events-and-the-event-model) | `astream_events`, event filtering, SSE | Cancel the model call on client disconnect |
| Multi-language summariser | [2.1](#21-prompt-templates), [3.6](#36-runnableconfig-tags-metadata-callbacks-concurrency-and-configurable-fields) | Prompt variables, configurable model alternatives | Route by detected language to different models |
| Order agent | [Stage 4](#4-stage-4-tools-agents--middleware) | `@tool`, `create_agent`, middleware | Human approval for refunds |
| Help-centre Q&A | [Stage 5](#5-stage-5-retrieval-rag--memory) | Splitters, embeddings, retrievers, citations | Hybrid search with a reranker |
| Chat with memory | [5.3](#53-conversation-memory-with-a-checkpointer) | Checkpointers, thread ids, trimming | Postgres checkpointer and summarisation |
| Traced and evaluated service | [Stage 6](#6-stage-6-production-observability-testing--deployment) | LangSmith tracing, datasets, CI | Block releases on evaluation regressions |

## 📝 Cheat Sheets

### CLI / Commands

```bash
# Environment
python -m venv .venv && source .venv/bin/activate
pip install -U "langchain-core>=1.7,<2" "langchain>=1.4,<2"
pip install -U langchain-openai langchain-anthropic langchain-ollama   # providers you use
pip install -U langchain-text-splitters langchain-community             # RAG building blocks
pip show langchain langchain-core | grep -E "Name|Version"

# Starter project
pip install -r requirements-dev.txt
pytest -q
ruff check . && ruff format --check .
uvicorn app.main:app --reload --port 8000
LC_MODEL=openai:gpt-5-mini uvicorn app.main:app --port 8000

# Calls
curl -s localhost:8000/health
curl -s -X POST localhost:8000/summarize -H 'content-type: application/json' -d '{"text":"..."}'
curl -sN -X POST localhost:8000/summarize/stream -H 'content-type: application/json' -d '{"text":"..."}'
curl -s -X POST localhost:8000/triage -H 'content-type: application/json' -d '{"text":"..."}'
curl -s -X POST localhost:8000/triage/batch -H 'content-type: application/json' -d '{"texts":["...","..."]}'

# Tracing
export LANGSMITH_TRACING=true LANGSMITH_API_KEY=lsv2_... LANGSMITH_PROJECT=learn-langchain

# Container
docker build -t learn-langchain . && docker run --rm -p 8000:8000 learn-langchain
```

### LCEL & Runnable Quick Reference

| Task | Code |
| --- | --- |
| Chat prompt | `ChatPromptTemplate.from_messages([("system", "..."), ("human", "{q}")])` |
| History slot | `MessagesPlaceholder("history", optional=True)` |
| Pre-fill variable | `prompt.partial(x="...")` |
| Basic chain | `prompt \| model \| StrOutputParser()` |
| JSON out | `prompt \| model \| JsonOutputParser()` |
| Typed out | `prompt \| model.with_structured_output(Schema)` |
| Parallel | `RunnableParallel(a=chain_a, b=chain_b)` or `{"a": chain_a, "b": chain_b}` |
| Keep input, add keys | `RunnablePassthrough.assign(k=chain)` |
| Select keys | `chain.pick(["k"])` |
| Function step | `RunnableLambda(f)`; streaming: `RunnableGenerator(gen)` |
| Branch | `RunnableBranch((cond, a), default)` |
| Retry | `runnable.with_retry(stop_after_attempt=3)` |
| Fallback | `runnable.with_fallbacks([backup], exception_key="exception")` |
| Name a step | `runnable.with_config(run_name="x", tags=["t"])` |
| Bind args | `model.bind(stop=["\n"])`, `model.bind_tools([tool])` |
| Batch | `chain.batch(inputs, config={"max_concurrency": 4}, return_exceptions=True)` |
| Events | `async for e in chain.astream_events(x, version="v2"): ...` |
| Draw | `chain.get_graph().draw_mermaid()` |

## 📚 Resources

- [LangChain Python documentation](https://docs.langchain.com/oss/python/langchain/overview)
- [LangChain 1.0 release notes and migration guide](https://docs.langchain.com/oss/python/releases/langchain-v1)
- [LangChain Python API reference](https://reference.langchain.com/python/)
- [LangChain source repository](https://github.com/langchain-ai/langchain)
- [LangChain releases on GitHub](https://github.com/langchain-ai/langchain/releases)
- [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangSmith documentation](https://docs.langchain.com/langsmith/home)
- [LangChain blog](https://blog.langchain.com/)

## 🤝 Contributing

Contributions are welcome. Read the [contributing guide](https://github.com/TheLearningHubOrg/.github/blob/main/CONTRIBUTING.md) and the [code of conduct](https://github.com/TheLearningHubOrg/.github/blob/main/CODE_OF_CONDUCT.md) before you open a pull request. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), which drive the automated changelog.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://www.langchain.com/) and its maintainers
- [LangGraph](https://www.langchain.com/langgraph) and [LangSmith](https://www.langchain.com/langsmith)
- [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/), [Pydantic](https://docs.pydantic.dev/), [pytest](https://docs.pytest.org/) and [Ruff](https://docs.astral.sh/ruff/), used by the starter project

## 🌐 Connect with me

- [Twitter](https://twitter.com/manthan_ank)
- [LinkedIn](https://www.linkedin.com/in/manthanank)
- [Facebook](https://www.facebook.com/manthanank/)
- [Instagram](https://www.instagram.com/manthan_ank/)
- [YouTube](https://www.youtube.com/@manthanank)
- [GitHub](https://github.com/manthanank)

## ☕ Support

If you like this learning repository and find it useful, consider buying me a coffee or sponsoring me through GitHub Sponsors. Your support helps me keep these guides up to date. Thank you!

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-donate-FFDD00?logo=buymeacoffee&logoColor=000)](https://www.buymeacoffee.com/manthanank)

[![Sponsor Me](https://img.shields.io/badge/Sponsor-GitHub-green?logo=github)](https://github.com/sponsors/manthanank)

---

Show your support by 🌟 the repository.
