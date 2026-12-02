import logging
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from agents import sales, marketing, owner_approval, operations, decline, supervisor_model
from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


class EventoraTeamState(TypedDict, total=False):
    message: str
    enquiry_context: str
    event: Optional[dict]
    pending_enquiry: bool
    approved: bool
    saved: bool
    reply: str
    post: str
    done: list[str]
    next: str
    reason: str


def supervisor(state: EventoraTeamState) -> dict:
    """Supervisor routes work using deterministic rules first, then model judgement."""
    done = state.get("done", [])
    if "marketing" in done or "operations" in done or ("sales" in done and not state.get("event")):
        choice, reason = "FINISH", "The requested task has already been handled or needs more details."
    elif state.get("event") and "sales" in done:
        choice, reason = "owner_approval", "A complete event request is ready for human approval."
    elif state.get("approved") is not None:
        choice, reason = "FINISH", "The approval workflow has completed."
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
    if state["next"] == "sales":
        return "sales"
    if state["next"] == "marketing":
        return "marketing"
    if state["next"] == "owner_approval":
        return "owner_approval"
    return END


def after_approval(state: EventoraTeamState) -> str:
    return "operations" if state.get("approved") else "decline"


builder = StateGraph(EventoraTeamState)
builder.add_node("supervisor", supervisor)
builder.add_node("sales", sales)
builder.add_node("marketing", marketing)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)
builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route,
    {"sales": "sales", "marketing": "marketing", "owner_approval": "owner_approval", END: END},
)
builder.add_edge("sales", "supervisor")
builder.add_edge("marketing", END)
builder.add_conditional_edges("owner_approval", after_approval, {"operations": "operations", "decline": "decline"})
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())
