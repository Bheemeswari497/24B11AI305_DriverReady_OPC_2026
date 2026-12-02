from typing import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from tools import llm, save_event_request


class EventRequest(BaseModel):
    """Structured event request prepared from the customer's message."""
    customer_name: str = Field(description="Customer's full name")
    event_type: str = Field(description="Type of event, such as wedding, birthday, engagement or corporate event")
    event_date: str = Field(description="Event date as stated by the customer")
    location: str = Field(description="City or venue location")
    guest_count: int = Field(description="Expected number of guests", ge=1)
    budget: float = Field(description="Customer's total event budget in Indian rupees", gt=0)
    services: list[str] = Field(description="Requested services, such as venue, catering, decoration, photography")


class EventoraState(TypedDict, total=False):
    message: str
    event: dict
    approved: bool
    reply: str


extractor = llm.with_structured_output(EventRequest)


def planning_and_sales(state: EventoraState) -> dict:
    """Prepare a structured draft; this node does not book or save anything."""
    event = extractor.invoke(state["message"])
    return {"event": event.model_dump()}


def owner_approval(state: EventoraState) -> dict:
    """Pause for a human decision before any event request is recorded."""
    decision = interrupt({
        "question": "Approve this event request?",
        "event": state["event"]
    })
    approved = str(decision).strip().lower() in {"yes", "y", "approve", "approved"}
    return {"approved": approved}


def operations(state: EventoraState) -> dict:
    """Record the request only after approval."""
    event = state["event"]
    save_event_request(event)
    return {
        "reply": (
            f"Your {event['event_type']} request has been recorded for "
            f"{event['event_date']} in {event['location']}. "
            "An Eventora coordinator can now follow up. This is not a confirmed vendor booking."
        )
    }


def decline(state: EventoraState) -> dict:
    return {
        "reply": (
            "The request was not approved, so Eventora did not save it as an approved request "
            "and no vendor booking was made."
        )
    }


def route_after_approval(state: EventoraState) -> str:
    return "operations" if state["approved"] else "decline"


builder = StateGraph(EventoraState)
builder.add_node("planning_and_sales", planning_and_sales)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "planning_and_sales")
builder.add_edge("planning_and_sales", "owner_approval")
builder.add_conditional_edges(
    "owner_approval",
    route_after_approval,
    {"operations": "operations", "decline": "decline"}
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

# InMemorySaver is suitable for this local learning exercise.
# Use a durable database-backed checkpointer before production deployment.
graph = builder.compile(checkpointer=InMemorySaver())
