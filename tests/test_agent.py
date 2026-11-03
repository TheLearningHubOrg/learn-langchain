"""Stage 4 exercise solution: an order agent tested offline with a scripted tool-calling model."""

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, ModelCallLimitMiddleware
from langchain.tools import tool
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.fakes import scripted, tool_call

calls: list[int] = []


@tool
def order_status(order_id: int) -> str:
    """Return the shipping status of an order."""
    calls.append(order_id)
    return "shipped" if order_id % 2 == 0 else "processing"


@tool
def refund(order_id: int) -> str:
    """Open a refund for an order."""
    return f"refund opened for {order_id}"


def answer(agent, text: str, config=None) -> dict:
    state = agent.invoke({"messages": [("user", text)]}, config)
    used = [c["name"] for m in state["messages"] if m.type == "ai" for c in m.tool_calls]
    return {"answer": state["messages"][-1].text, "tool_calls": used}


def test_agent_calls_the_tool_and_answers():
    model = scripted(
        [
            AIMessage("", tool_calls=[tool_call("order_status", {"order_id": 42}, "c1")]),
            AIMessage("Order 42 has shipped."),
        ]
    )
    agent = create_agent(model, tools=[order_status])
    assert answer(agent, "Where is order 42?") == {"answer": "Order 42 has shipped.", "tool_calls": ["order_status"]}
    assert calls[-1] == 42


def test_model_call_limit_ends_a_runaway_loop():
    looping = scripted(
        [AIMessage("", tool_calls=[tool_call("order_status", {"order_id": 1}, f"c{i}")]) for i in range(9)]
    )
    agent = create_agent(looping, tools=[order_status], middleware=[ModelCallLimitMiddleware(run_limit=2)])
    messages = agent.invoke({"messages": [("user", "loop")]})["messages"]
    assert "limit" in messages[-1].text.lower()
    assert sum(1 for m in messages if m.type == "tool") == 2


def test_refund_waits_for_approval_and_reject_skips_the_tool():
    model = scripted(
        [AIMessage("", tool_calls=[tool_call("refund", {"order_id": 7}, "c1")]), AIMessage("Refund not opened.")]
    )
    agent = create_agent(
        model,
        tools=[refund],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"refund": True})],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t-reject"}}
    paused = agent.invoke({"messages": [("user", "refund 7")]}, config)
    assert paused["__interrupt__"][0].value["action_requests"][0]["name"] == "refund"
    done = agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": "not eligible"}]}), config)
    tool_messages = [m for m in done["messages"] if m.type == "tool"]
    assert "refund opened" not in tool_messages[-1].text
    assert done["messages"][-1].text == "Refund not opened."
