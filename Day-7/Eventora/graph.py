from typing import Optional, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from tools import llm, save_event_request


PLACEHOLDER_VALUES = {
    "", "unknown", "n/a", "na", "none", "null", "tbd",
    "not specified", "not provided", "missing",
}

EXTRACTION_SYSTEM_PROMPT = (
    "You are Eventora's Planning & Sales intake assistant. "
    "Extract ONLY the event details explicitly stated by the customer: "
    "customer_name, event_type, event_date, location, guest_count, budget, and services. "
    "Leave any missing field as null (or an empty list for services) instead of guessing. "
    "If the customer gives a zero or negative guest count or budget, extract that exact number "
    "so validation can catch it. Never invent details or claim a booking is confirmed."
)


class ExtractedEventDraft(BaseModel):
    """Raw structured extraction before strict validation."""
    customer_name: Optional[str] = Field(default=None, description="Customer's full name if stated")
    event_type: Optional[str] = Field(default=None, description="Type of event if stated")
    event_date: Optional[str] = Field(default=None, description="Event date as stated by the customer")
    location: Optional[str] = Field(default=None, description="City or venue location if stated")
    guest_count: Optional[int] = Field(default=None, description="Expected number of guests if stated")
    budget: Optional[float] = Field(default=None, description="Total event budget in Indian rupees if stated")
    services: list[str] = Field(default_factory=list, description="Requested services if stated")


class EventRequest(BaseModel):
    """Validated structured event request prepared from the customer's message."""
    customer_name: str = Field(min_length=1, description="Customer's full name")
    event_type: str = Field(min_length=1, description="Type of event, such as wedding, birthday, engagement or corporate event")
    event_date: str = Field(min_length=1, description="Event date as stated by the customer")
    location: str = Field(min_length=1, description="City or venue location")
    guest_count: int = Field(description="Expected number of guests", ge=1)
    budget: float = Field(description="Customer's total event budget in Indian rupees", gt=0)
    services: list[str] = Field(min_length=1, description="Requested services, such as venue, catering, decoration, photography")


class EventoraState(TypedDict, total=False):
    message: str
    event: dict
    validation_error: str
    approved: bool
    saved: bool
    reply: str


extractor = llm.with_structured_output(ExtractedEventDraft)


def _clean_text(value: Optional[str]) -> str:
    """Return stripped text, or an empty string if it is missing or a placeholder."""
    if value is None:
        return ""
    cleaned = str(value).strip()
    if cleaned.lower() in PLACEHOLDER_VALUES:
        return ""
    return cleaned


def validate_event_draft(draft: ExtractedEventDraft) -> tuple[Optional[EventRequest], str]:
    """Validate extracted event fields and return clear feedback when anything is missing or invalid."""
    missing_fields: list[str] = []
    invalid_reasons: list[str] = []

    customer_name = _clean_text(draft.customer_name)
    event_type = _clean_text(draft.event_type)
    event_date = _clean_text(draft.event_date)
    location = _clean_text(draft.location)

    if not customer_name:
        missing_fields.append("customer name")
    if not event_type:
        missing_fields.append("event type")
    if not event_date:
        missing_fields.append("event date")
    if not location:
        missing_fields.append("location")

    if draft.guest_count is None:
        missing_fields.append("guest count")
    elif draft.guest_count < 1:
        invalid_reasons.append(f"guest count ({draft.guest_count}) must be at least 1")

    if draft.budget is None:
        missing_fields.append("budget")
    elif draft.budget <= 0:
        invalid_reasons.append(f"budget ({draft.budget}) must be greater than 0")

    cleaned_services: list[str] = []
    seen_services: set[str] = set()
    for service in draft.services or []:
        text = _clean_text(service)
        if text and text.lower() not in seen_services:
            seen_services.add(text.lower())
            cleaned_services.append(text)
    if not cleaned_services:
        missing_fields.append("services")

    problems: list[str] = []
    if missing_fields:
        problems.append("Missing details: " + ", ".join(missing_fields) + ".")
    if invalid_reasons:
        problems.append("Invalid details: " + "; ".join(invalid_reasons) + ".")

    if problems:
        return None, " ".join(problems)

    try:
        validated = EventRequest(
            customer_name=customer_name,
            event_type=event_type,
            event_date=event_date,
            location=location,
            guest_count=draft.guest_count,  # type: ignore[arg-type]
            budget=draft.budget,            # type: ignore[arg-type]
            services=cleaned_services,
        )
        return validated, ""
    except ValidationError as exc:
        return None, f"Invalid event details: {exc.errors()[0]['msg']}."


def planning_and_sales(state: EventoraState) -> dict:
    """Prepare and validate a structured draft; this node does not book or save anything."""
    draft = extractor.invoke([
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=state["message"]),
    ])
    if isinstance(draft, dict):
        draft = ExtractedEventDraft(**draft)

    validated, error = validate_event_draft(draft)
    if error or validated is None:
        return {
            "event": {},
            "validation_error": error,
            "reply": (
                "I couldn't prepare this event request yet.\n"
                f"{error}\n"
                "Please include customer name, event type, date, location, "
                "guest count (at least 1), budget (greater than 0), and requested services."
            ),
        }

    return {
        "event": validated.model_dump(),
        "validation_error": "",
    }


def route_after_planning(state: EventoraState) -> str:
    """Only ask for owner approval when the extracted event request is complete and valid."""
    if state.get("validation_error") or not state.get("event"):
        return "invalid"
    return "owner_approval"


def owner_approval(state: EventoraState) -> dict:
    """Pause for a human decision before any event request is recorded."""
    decision = interrupt({
        "question": "Approve this event request?",
        "event": state["event"],
    })
    approved = str(decision).strip().lower() in {"yes", "y", "approve", "approved"}
    return {"approved": approved}


def operations(state: EventoraState) -> dict:
    """Record the request only after explicit owner approval and prevent duplicate saves."""
    if not state.get("approved") or not state.get("event"):
        return {
            "saved": False,
            "reply": (
                "The request could not be saved because approval or event details were missing. "
                "No vendor booking, reservation, or payment was made."
            ),
        }

    if state.get("saved"):
        return {
            "saved": True,
            "reply": (
                "This approved event request was already saved in this session. "
                "No duplicate entry was added, and no vendor booking, reservation, or payment is confirmed."
            ),
        }

    event = state["event"]
    was_saved = save_event_request(event)
    if not was_saved:
        return {
            "saved": False,
            "reply": (
                f"An identical {event['event_type']} request for {event['customer_name']} on "
                f"{event['event_date']} in {event['location']} was already recorded earlier, "
                "so no duplicate row was added. Note: This only records an event request and "
                "does not confirm any vendor booking, reservation, or payment."
            ),
        }

    return {
        "saved": True,
        "reply": (
            f"Your {event['event_type']} request has been recorded for "
            f"{event['event_date']} in {event['location']}. "
            "An Eventora coordinator can now follow up. "
            "Note: This only records an approved event request and does not confirm any vendor booking, reservation, or payment."
        ),
    }


def decline(state: EventoraState) -> dict:
    """Respond politely when the owner declines without saving the request."""
    return {
        "saved": False,
        "reply": (
            "The request was not approved, so Eventora did not save it as an approved request "
            "and no vendor booking, reservation, or payment was made."
        ),
    }


def route_after_approval(state: EventoraState) -> str:
    return "operations" if state.get("approved") else "decline"


builder = StateGraph(EventoraState)
builder.add_node("planning_and_sales", planning_and_sales)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "planning_and_sales")
builder.add_conditional_edges(
    "planning_and_sales",
    route_after_planning,
    {"owner_approval": "owner_approval", "invalid": END},
)
builder.add_conditional_edges(
    "owner_approval",
    route_after_approval,
    {"operations": "operations", "decline": "decline"},
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

# InMemorySaver is suitable for this local learning exercise.
# Use a durable database-backed checkpointer before production deployment.
graph = builder.compile(checkpointer=InMemorySaver())
