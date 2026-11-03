"""Stage 4: tools, the tool-calling loop, create_agent, middleware and human approval."""

from dataclasses import dataclass
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
    ToolErrorMiddleware,
    before_model,
    wrap_tool_call,
)
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.fakes import scripted, tool_call

ORDERS = {42: "shipped", 7: "processing"}


@tool
def order_status(order_id: int) -> str:
    """Return the shipping status of an order. Use it whenever the user mentions an order number."""
    return ORDERS.get(order_id, "unknown order")


@tool(parse_docstring=True)
def refund(order_id: int, reason: Literal["damaged", "late", "other"]) -> str:
    """Open a refund request.

    Args:
        order_id: The numeric order identifier.
        reason: Why the customer wants a refund.
    """
    return f"refund opened for {order_id} ({reason})"


@dataclass
class SupportContext:
    tenant: str


@tool
def tenant_plan(runtime: ToolRuntime[SupportContext]) -> str:
    """Return the support plan of the current customer."""
    return "premium" if runtime.context.tenant == "acme" else "basic"


# 1. Tools are Runnables with a JSON schema the model reads.
print("schema:", refund.args)
print("direct call:", order_status.invoke({"order_id": 42}))

# 2. The loop by hand: model -> tool calls -> ToolMessages -> model.
model = scripted(
    [
        AIMessage("", tool_calls=[tool_call("order_status", {"order_id": 42}, "c1")]),
        AIMessage("Order 42 has shipped."),
    ]
)
tools = {t.name: t for t in (order_status, refund)}
messages = [HumanMessage("Where is order 42?")]
for _ in range(5):
    ai = model.invoke(messages)
    messages.append(ai)
    if not ai.tool_calls:
        break
    for call in ai.tool_calls:
        messages.append(ToolMessage(str(tools[call["name"]].invoke(call["args"])), tool_call_id=call["id"]))
print("manual loop:", [m.type for m in messages], "->", messages[-1].text)

# 3. create_agent runs the same loop as a LangGraph graph.
agent = create_agent(
    scripted(
        [
            AIMessage("", tool_calls=[tool_call("order_status", {"order_id": 7}, "c1")]),
            AIMessage("Order 7 is still processing."),
        ]
    ),
    tools=[order_status],
    system_prompt="You are a support agent. Use tools for anything about orders.",
)
for update in agent.stream({"messages": [("user", "Where is order 7?")]}, stream_mode="updates"):
    for node, delta in update.items():
        print("update from", node, "->", [m.type for m in delta["messages"]])

# 4. Runtime context reaches tools through ToolRuntime, never through the prompt.
ctx_agent = create_agent(
    scripted([AIMessage("", tool_calls=[tool_call("tenant_plan", {}, "c1")]), AIMessage("You are on premium.")]),
    tools=[tenant_plan],
    context_schema=SupportContext,
)
state = ctx_agent.invoke({"messages": [("user", "Which plan am I on?")]}, context=SupportContext(tenant="acme"))
print("tool saw context:", state["messages"][2].text)

# 5. Middleware: a guard, an audit wrapper and limits.
audit: list[str] = []


@before_model
def reject_empty(state: AgentState, runtime) -> None:
    if not state["messages"][-1].text.strip():
        raise ValueError("empty user message")


@wrap_tool_call
def audited(request, handler):
    audit.append(f"{request.tool_call['name']}({request.tool_call['args']})")
    return handler(request)


looping = scripted(
    [AIMessage("", tool_calls=[tool_call("order_status", {"order_id": 42}, f"c{i}")]) for i in range(10)]
)
limited = create_agent(
    looping,
    tools=[order_status],
    middleware=[reject_empty, audited, ModelCallLimitMiddleware(run_limit=3), ToolCallLimitMiddleware(run_limit=2)],
)
final = limited.invoke({"messages": [("user", "Loop forever")]})
print("audit log:", audit)
print("limit messages:", final["messages"][-2].text, "|", final["messages"][-1].text)

# 6. Human in the loop: the run pauses before refund and resumes with a decision.
hitl = create_agent(
    scripted(
        [
            AIMessage("", tool_calls=[tool_call("refund", {"order_id": 42, "reason": "late"}, "c1")]),
            AIMessage("I opened the refund."),
        ]
    ),
    tools=[refund],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"refund": True})],
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": "ticket-1"}}
paused = hitl.invoke({"messages": [("user", "Order 42 arrived late, refund it")]}, config)
request = paused["__interrupt__"][0].value["action_requests"][0]
print("waiting for approval:", request["name"], request["args"])
edited = {"type": "edit", "edited_action": {"name": "refund", "args": {"order_id": 42, "reason": "damaged"}}}
resumed = hitl.invoke(Command(resume={"decisions": [edited]}), config)
print("after edit:", resumed["messages"][-2].text.splitlines()[-1], "|", resumed["messages"][-1].text)


# 7. Tool errors: by default an exception inside a tool aborts the run.
# ToolErrorMiddleware turns the exceptions you choose into error ToolMessages the model can read.
@tool
def inventory(sku: str) -> int:
    """Return units in stock for a SKU."""
    raise TimeoutError("inventory service timed out")


def explain_timeouts(exc: Exception, request) -> str | None:
    if isinstance(exc, TimeoutError):
        return f"{request.tool_call['name']} is temporarily unavailable; tell the user to retry later."
    return None  # anything else propagates


resilient = create_agent(
    scripted(
        [AIMessage("", tool_calls=[tool_call("inventory", {"sku": "A1"}, "c1")]), AIMessage("Please retry later.")]
    ),
    tools=[inventory],
    middleware=[ToolErrorMiddleware(explain_timeouts)],
)
msgs = resilient.invoke({"messages": [("user", "Is A1 in stock?")]})["messages"]
print("tool error surfaced as:", msgs[2].status, "-", msgs[2].text)
