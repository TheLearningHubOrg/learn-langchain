"""Masterclass M1: class-based middleware, hook order, jumps and per-run state."""

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest, ModelResponse, hook_config
from langchain.tools import tool
from langchain_core.messages import AIMessage

from app.fakes import scripted, tool_call

trace: list[str] = []


class Tracer(AgentMiddleware):
    """Records the order in which hooks fire."""

    def __init__(self, label: str) -> None:
        super().__init__()
        self.label = label

    @property
    def name(self) -> str:  # create_agent rejects two middleware with the same name
        return f"Tracer[{self.label}]"

    def before_model(self, state: AgentState, runtime) -> None:
        trace.append(f"{self.label}.before_model")

    def wrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        trace.append(f"{self.label}.wrap_model:enter")
        response = handler(request)
        trace.append(f"{self.label}.wrap_model:exit")
        return response

    def after_model(self, state: AgentState, runtime) -> None:
        trace.append(f"{self.label}.after_model")


class TokenBudget(AgentMiddleware):
    """Ends the run cleanly once the run's AI messages exceed a word budget."""

    def __init__(self, max_words: int) -> None:
        super().__init__()
        self.max_words = max_words

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime) -> dict[str, Any] | None:
        used = sum(len(m.text.split()) for m in state["messages"] if m.type == "ai")
        if used >= self.max_words:
            return {"messages": [AIMessage("Budget reached; handing over to a person.")], "jump_to": "end"}
        return None


class ShortAnswers(AgentMiddleware):
    """Rewrites the request: adds an instruction without touching stored state."""

    def wrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        prompt = (request.system_prompt or "") + "\nAnswer in at most two sentences."
        return handler(request.override(system_prompt=prompt))


@tool
def lookup(term: str) -> str:
    """Look up a term in the glossary."""
    return f"{term}: a word the glossary knows"


turns = [AIMessage("", tool_calls=[tool_call("lookup", {"term": "LCEL"}, "c1")]), AIMessage("LCEL is a pipe syntax.")]
agent = create_agent(scripted(turns), tools=[lookup], middleware=[Tracer("outer"), Tracer("inner"), ShortAnswers()])
agent.invoke({"messages": [("user", "What is LCEL?")]})
print("first model turn:", trace[:8])

chatty = scripted([AIMessage("word " * 30, tool_calls=[tool_call("lookup", {"term": "x"}, f"c{i}")]) for i in range(5)])
budgeted = create_agent(chatty, tools=[lookup], middleware=[TokenBudget(max_words=50)])
messages = budgeted.invoke({"messages": [("user", "Talk a lot")]})["messages"]
print("budget stop:", messages[-1].text, "| model turns:", sum(1 for m in messages if m.type == "ai") - 1)
