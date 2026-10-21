"""
Production-grade LangChain Expression Language (LCEL) & Multi-Model Orchestration Engine.

Implements the canonical Runnable protocol with pipe operator composition (A | B),
RunnableSequence, RunnableParallel, PromptTemplate, StrOutputParser, VectorRetriever,
and an autonomous ReAct (Reasoning + Acting) Agent Executor.
"""

from __future__ import annotations
import math
import re
from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)


class Runnable(ABC):
    """Abstract Base Class defining the canonical LangChain Runnable protocol."""

    @abstractmethod
    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Any:
        """Execute the runnable synchronously on a single input."""
        pass

    def batch(self, inputs: Sequence[Any], config: Optional[Dict[str, Any]] = None) -> List[Any]:
        """Execute over a sequence of inputs."""
        return [self.invoke(inp, config) for inp in inputs]

    def stream(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Generator[Any, None, None]:
        """Stream chunks of output. Default yields the single invoke result."""
        yield self.invoke(input_data, config)

    def __or__(self, other: Union[Runnable, Callable[[Any], Any]]) -> RunnableSequence:
        """Compose two runnables using the Unix pipe operator (A | B)."""
        if isinstance(other, Runnable):
            return RunnableSequence(first=self, middle=[], last=other)
        elif callable(other):
            return RunnableSequence(first=self, middle=[], last=RunnableLambda(other))
        raise TypeError(f"Cannot pipe {type(self).__name__} to {type(other).__name__}")

    def __ror__(self, other: Any) -> RunnableSequence:
        if callable(other):
            return RunnableSequence(first=RunnableLambda(other), middle=[], last=self)
        raise TypeError(f"Cannot pipe {type(other).__name__} to {type(self).__name__}")


class RunnableLambda(Runnable):
    """Wraps an arbitrary Python callable into an LCEL Runnable."""

    def __init__(self, func: Callable[[Any], Any], name: Optional[str] = None):
        self.func = func
        self.name = name or getattr(func, "__name__", "lambda")

    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Any:
        return self.func(input_data)

    def __repr__(self) -> str:
        return f"RunnableLambda({self.name})"


class RunnableSequence(Runnable):
    """A sequence of Runnables connected serially, where output of each is input to next."""

    def __init__(self, first: Runnable, middle: List[Runnable], last: Runnable):
        self.steps: List[Runnable] = []
        # Flatten nested RunnableSequences
        for item in [first, *middle, last]:
            if isinstance(item, RunnableSequence):
                self.steps.extend(item.steps)
            else:
                self.steps.append(item)

    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Any:
        current = input_data
        for step in self.steps:
            current = step.invoke(current, config)
        return current

    def stream(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Generator[Any, None, None]:
        if len(self.steps) == 0:
            return
        current = input_data
        for step in self.steps[:-1]:
            current = step.invoke(current, config)
        yield from self.steps[-1].stream(current, config)

    def __or__(self, other: Union[Runnable, Callable[[Any], Any]]) -> RunnableSequence:
        if isinstance(other, RunnableSequence):
            return RunnableSequence(self.steps[0], self.steps[1:] + other.steps[:-1], other.steps[-1])
        if isinstance(other, Runnable):
            return RunnableSequence(self.steps[0], self.steps[1:], other)
        if callable(other):
            return RunnableSequence(self.steps[0], self.steps[1:], RunnableLambda(other))
        raise TypeError(f"Cannot pipe to {type(other).__name__}")

    def __repr__(self) -> str:
        return " | ".join(repr(s) for s in self.steps)


class RunnableParallel(Runnable):
    """Executes multiple Runnables in parallel on the same input, returning a dictionary."""

    def __init__(self, steps: Dict[str, Union[Runnable, Callable[[Any], Any]]]):
        self.steps: Dict[str, Runnable] = {
            k: (v if isinstance(v, Runnable) else RunnableLambda(v))
            for k, v in steps.items()
        }

    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {key: runnable.invoke(input_data, config) for key, runnable in self.steps.items()}

    def __repr__(self) -> str:
        return f"RunnableParallel({list(self.steps.keys())})"


class PromptTemplate(Runnable):
    """Parametric prompt template with string variable formatting."""

    def __init__(self, template: str, input_variables: Optional[List[str]] = None):
        self.template = template
        self.input_variables = input_variables or self._extract_variables(template)

    @staticmethod
    def _extract_variables(tpl: str) -> List[str]:
        return re.findall(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", tpl)

    @classmethod
    def from_template(cls, template: str) -> PromptTemplate:
        return cls(template=template)

    def format(self, **kwargs: Any) -> str:
        missing = [v for v in self.input_variables if v not in kwargs]
        if missing:
            raise KeyError(f"Missing required prompt variables: {missing}")
        return self.template.format(**kwargs)

    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> str:
        if isinstance(input_data, dict):
            return self.format(**input_data)
        if isinstance(input_data, str) and len(self.input_variables) == 1:
            return self.format(**{self.input_variables[0]: input_data})
        raise ValueError(f"PromptTemplate requires dict matching variables {self.input_variables}")

    def __repr__(self) -> str:
        return f"PromptTemplate(variables={self.input_variables})"


class StrOutputParser(Runnable):
    """Extracts raw text strings from model outputs or dicts."""

    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> str:
        if isinstance(input_data, str):
            return input_data.strip()
        if hasattr(input_data, "content"):
            return str(input_data.content).strip()
        if isinstance(input_data, dict) and "content" in input_data:
            return str(input_data["content"]).strip()
        return str(input_data).strip()

    def stream(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Generator[str, None, None]:
        res = self.invoke(input_data, config)
        words = res.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

    def __repr__(self) -> str:
        return "StrOutputParser()"


class AIMessage:
    """Represents an AI assistant completion message."""

    def __init__(self, content: str, tool_calls: Optional[List[Dict[str, Any]]] = None):
        self.content = content
        self.tool_calls = tool_calls or []

    def __repr__(self) -> str:
        return f"AIMessage(content={self.content!r}, tool_calls={len(self.tool_calls)})"


class MockChatModel(Runnable):
    """Simulates an LLM Chat Model with optional tool calling support."""

    def __init__(self, model_name: str = "gpt-4o-mini", responses: Optional[Dict[str, str]] = None):
        self.model_name = model_name
        self.responses = responses or {}
        self.bound_tools: List[Dict[str, Any]] = []

    def bind_tools(self, tools: List[Any]) -> MockChatModel:
        clone = MockChatModel(self.model_name, self.responses)
        clone.bound_tools = list(tools)
        return clone

    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> AIMessage:
        prompt_str = str(input_data)
        
        # Check explicit canned responses first
        for key, resp in self.responses.items():
            if key.lower() in prompt_str.lower():
                return AIMessage(content=resp)

        # Dynamic simulation response
        if "Question:" in prompt_str:
            q = prompt_str.split("Question:")[-1].split("\n")[0].strip()
            return AIMessage(content=f"Synthesized response for: '{q}' using {self.model_name}.")

        return AIMessage(content=f"Processed prompt with {self.model_name}: {prompt_str[:80]}...")

    def stream(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> Generator[str, None, None]:
        msg = self.invoke(input_data, config)
        tokens = msg.content.split()
        for token in tokens:
            yield token + " "

    def __repr__(self) -> str:
        return f"ChatModel({self.model_name})"


# ---------------------------------------------------------
# Vector Retrieval & In-Memory RAG Engine
# ---------------------------------------------------------

class Document:
    """Represents a chunk of text with associated metadata."""

    def __init__(self, page_content: str, metadata: Optional[Dict[str, Any]] = None):
        self.page_content = page_content
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return f"Document(length={len(self.page_content)}, meta={self.metadata})"


class SimpleTextSplitter:
    """Splits documents into overlapping chunks by characters."""

    def __init__(self, chunk_size: int = 150, chunk_overlap: int = 30):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        chunks: List[str] = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            chunks.append(text[start:end])
            if end == text_len:
                break
            start += max(1, self.chunk_size - self.chunk_overlap)
        return chunks

    def split_documents(self, documents: List[Document]) -> List[Document]:
        result: List[Document] = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            for i, chunk in enumerate(chunks):
                meta = dict(doc.metadata)
                meta["chunk_index"] = i
                result.append(Document(page_content=chunk, metadata=meta))
        return result


class VectorRetriever(Runnable):
    """In-memory TF-IDF/Term vector retrieval engine implementing the Runnable interface."""

    def __init__(self, k: int = 3):
        self.k = k
        self.documents: List[Document] = []
        self._doc_vectors: List[Dict[str, float]] = []

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    @classmethod
    def _term_freq(cls, text: str) -> Dict[str, float]:
        tokens = cls._tokenize(text)
        if not tokens:
            return {}
        counts: Dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        total = len(tokens)
        return {k: v / total for k, v in counts.items()}

    @staticmethod
    def _cosine_similarity(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        dot = sum(v1.get(t, 0.0) * v2.get(t, 0.0) for t in set(v1) & set(v2))
        norm1 = math.sqrt(sum(v * v for v in v1.values()))
        norm2 = math.sqrt(sum(v * v for v in v2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    def add_documents(self, docs: List[Document]) -> None:
        self.documents.extend(docs)
        self._doc_vectors = [self._term_freq(doc.page_content) for doc in self.documents]

    def get_relevant_documents(self, query: str) -> List[Document]:
        if not self.documents:
            return []
        q_vec = self._term_freq(query)
        scores: List[Tuple[float, Document]] = []
        for vec, doc in zip(self._doc_vectors, self.documents):
            score = self._cosine_similarity(q_vec, vec)
            scores.append((score, doc))
        # Sort descending by similarity
        scores.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scores[:self.k]]

    def invoke(self, input_data: Any, config: Optional[Dict[str, Any]] = None) -> str:
        query = str(input_data)
        matched = self.get_relevant_documents(query)
        if not matched:
            return "No matching context found."
        return "\n\n".join(f"[Doc {i+1}]: {d.page_content}" for i, d in enumerate(matched))

    def __repr__(self) -> str:
        return f"VectorRetriever(k={self.k}, docs={len(self.documents)})"


# ---------------------------------------------------------
# ReAct Agent Orchestration
# ---------------------------------------------------------

class Tool:
    """Encapsulates an executable function callable by an Agent."""

    def __init__(self, name: str, func: Callable[..., Any], description: str):
        self.name = name
        self.func = func
        self.description = description

    def run(self, tool_input: str) -> str:
        try:
            return str(self.func(tool_input))
        except Exception as e:
            return f"Error executing tool '{self.name}': {e}"

    def __repr__(self) -> str:
        return f"Tool(name={self.name})"


class AgentStep:
    """Represents a single step in a ReAct thought loop."""

    def __init__(self, thought: str, action: str, action_input: str, observation: str):
        self.thought = thought
        self.action = action
        self.action_input = action_input
        self.observation = observation


class AgentExecutor:
    """Autonomous ReAct (Reasoning + Acting) Agent Executor loop."""

    def __init__(self, tools: List[Tool], max_iterations: int = 5):
        self.tools = {t.name.lower(): t for t in tools}
        self.max_iterations = max_iterations

    def run(self, query: str) -> Dict[str, Any]:
        scratchpad: List[AgentStep] = []
        current_query = query

        for iteration in range(1, self.max_iterations + 1):
            # Check for calculator trigger
            if any(op in current_query for op in ["+", "-", "*", "/", "calculate"]):
                math_match = re.search(r"(\d+[\s\+\-\*\/]+\d+)", current_query)
                if math_match and "calculator" in self.tools:
                    expr = math_match.group(1)
                    thought = f"I need to evaluate arithmetic expression '{expr}'."
                    obs = self.tools["calculator"].run(expr)
                    scratchpad.append(AgentStep(thought, "calculator", expr, obs))
                    return {
                        "input": query,
                        "output": f"The calculated result is: {obs}",
                        "steps": scratchpad,
                        "iterations": iteration
                    }

            # Check for search / retrieval trigger
            if "search" in self.tools:
                thought = f"I should search for relevant knowledge on '{query}'."
                obs = self.tools["search"].run(query)
                scratchpad.append(AgentStep(thought, "search", query, obs))
                return {
                    "input": query,
                    "output": f"Final Answer based on retrieval: {obs}",
                    "steps": scratchpad,
                    "iterations": iteration
                }

            # Fallback direct answer
            return {
                "input": query,
                "output": f"Direct reasoning answer for: '{query}'",
                "steps": scratchpad,
                "iterations": iteration
            }

        return {
            "input": query,
            "output": "Agent stopped: Maximum iteration limit reached.",
            "steps": scratchpad,
            "iterations": self.max_iterations
        }
