"""Masterclass M5: a supervisor that calls specialist agents as tools, and a graph-level handoff."""

from typing import Literal

from langchain.agents import AgentState, create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.fakes import scripted, tool_call
from app.rules_model import classify


@tool
def invoice_total(month: str) -> str:
    """Return the invoice total for a month such as '2026-10'."""
    return f"{month}: 49.00 EUR"


billing_agent = create_agent(
    scripted(
        [AIMessage("", tool_calls=[tool_call("invoice_total", {"month": "2026-10"}, "b1")]), AIMessage("49.00 EUR")]
    ),
    tools=[invoice_total],
    name="billing_agent",
)


@tool
def ask_billing(question: str) -> str:
    """Delegate a billing question to the billing specialist. Pass the full question."""
    result = billing_agent.invoke({"messages": [("user", question)]})
    return result["messages"][-1].text  # only the final answer returns; the sub-agent's history stays private


supervisor = create_agent(
    scripted(
        [
            AIMessage("", tool_calls=[tool_call("ask_billing", {"question": "October invoice total?"}, "s1")]),
            AIMessage("Your October invoice is 49.00 EUR."),
        ]
    ),
    tools=[ask_billing],
    system_prompt="Route billing questions to ask_billing. Answer the user with the specialist's result.",
)
out = supervisor.invoke({"messages": [("user", "How much was my October invoice?")]})
print("supervisor messages:", [m.type for m in out["messages"]], "->", out["messages"][-1].text)


# A graph-level handoff: a triage node returns Command(goto=...) to choose the next agent node.
def triage(state: AgentState) -> Command[Literal["billing", "general"]]:
    category = classify(state["messages"][-1].text)["category"]
    return Command(goto="billing" if category == "billing" else "general")


def general(state: AgentState) -> dict:
    return {"messages": [AIMessage("A general agent will help you.")]}


def billing(state: AgentState) -> dict:
    answer = billing_agent.invoke({"messages": state["messages"][-1:]})["messages"][-1]
    return {"messages": [answer]}


g = StateGraph(AgentState)
g.add_node("triage", triage)
g.add_node("billing", billing)
g.add_node("general", general)
g.add_edge(START, "triage")
g.add_edge("billing", END)
g.add_edge("general", END)
router = g.compile()
billing_agent = create_agent(  # fresh script for the second use
    scripted([AIMessage("Your invoice is 49.00 EUR.")]), tools=[invoice_total], name="billing_agent"
)
print("handoff (billing):", router.invoke({"messages": [("user", "Question about my invoice")]})["messages"][-1].text)
print("handoff (general):", router.invoke({"messages": [("user", "Do you ship to Norway?")]})["messages"][-1].text)
