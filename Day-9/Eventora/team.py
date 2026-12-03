"""Day 9 LangGraph supervisor & multi-agent team graph (Enquiry -> Planning -> Budget -> Approval -> Operations/Decline)."""
import logging
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, SystemMessage

from agents import (
    budget_agent,
    decline,
    is_structured_event_input,
    marketing,
    operations,
    owner_approval,
    planning_agent,
    sales,
    supervisor_model,
)

logger = logging.getLogger("eventora")


class EventoraTeamState(TypedDict, total=False):
    message: str
    draft_fields: dict
    event_id: str
    event: Optional[dict]
    event_plan: str
    budget_summary: str
    pending_enquiry: bool
    approved: bool
    saved: bool
    storage_backend: str
    email_status: str
    owner_email_status: str
    reply: str
    post: str
    done: list[str]
    next: str
    reason: str


def supervisor(state: EventoraTeamState) -> dict:
    """Supervisor routes work deterministically through the Eventora multi-agent pipeline."""
    done = state.get("done", [])
    if "marketing" in done or "operations" in done or ("sales" in done and not state.get("event")):
        choice, reason = "FINISH", "The requested task has already been handled or needs more details."
    elif state.get("event") and "sales" in done and "planning" not in done:
        choice, reason = "planning_agent", "Validated event is ready for the Planning Agent."
    elif state.get("event") and "planning" in done and "budgeting" not in done:
        choice, reason = "budget_agent", "Event plan is ready for the Budget Agent."
    elif state.get("event") and "budgeting" in done and state.get("approved") is None:
        choice, reason = "owner_approval", "Event plan and budget are ready for manager approval."
    elif state.get("approved") is not None:
        choice, reason = "FINISH", "The approval workflow has completed."
    elif is_structured_event_input(state.get("message", "")) or state.get("draft_fields"):
        choice, reason = "sales", "Structured event input or active draft routed to Event Enquiry Agent."
    else:
        decision = supervisor_model.invoke([
            SystemMessage(content=(
                "You are the Eventora supervisor. Choose 'marketing' for requests to write social posts, "
                "captions, promotions, invitations, or event advertisements. Choose 'sales' for customer "
                "event enquiries, event planning requests, greetings, or general questions about Eventora. "
                "Choose 'FINISH' only if a specialist has already handled the request. "
                "Never claim to book vendors or publish content."
            )),
            HumanMessage(content=state.get("message", "")),
        ])
        choice, reason = decision.next, decision.reason
        if choice == "FINISH" and not done:
            choice = "sales"
            reason = "Routing unanswered customer message to Event Enquiry Agent."
    logger.info("supervisor -> %s | %s", choice, reason)
    return {"next": choice, "reason": reason}


def route(state: EventoraTeamState) -> str:
    target = state["next"]
    if target in {"sales", "marketing", "planning_agent", "budget_agent", "owner_approval"}:
        return target
    return END


def after_approval(state: EventoraTeamState) -> str:
    return "operations" if state.get("approved") else "decline"


builder = StateGraph(EventoraTeamState)
builder.add_node("supervisor", supervisor)
builder.add_node("sales", sales)
builder.add_node("planning_agent", planning_agent)
builder.add_node("budget_agent", budget_agent)
builder.add_node("marketing", marketing)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route,
    {
        "sales": "sales",
        "planning_agent": "planning_agent",
        "budget_agent": "budget_agent",
        "marketing": "marketing",
        "owner_approval": "owner_approval",
        END: END,
    },
)
builder.add_edge("sales", "supervisor")
builder.add_edge("planning_agent", "supervisor")
builder.add_edge("budget_agent", "supervisor")
builder.add_edge("marketing", END)
builder.add_conditional_edges("owner_approval", after_approval, {"operations": "operations", "decline": "decline"})
builder.add_edge("operations", END)
builder.add_edge("decline", END)

# InMemorySaver stores checkpoints in memory; pending approvals expire if the process restarts.
graph = builder.compile(checkpointer=InMemorySaver())
