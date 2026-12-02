from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from tools import llm, save_event_request


PLACEHOLDER_VALUES = {
    "", "unknown", "n/a", "na", "none", "null", "tbd",
    "not specified", "not provided", "missing",
}


class EventRequest(BaseModel):
    customer_name: str = Field(min_length=1, description="Customer's name")
    event_type: str = Field(min_length=1, description="Wedding, birthday, engagement, corporate event, etc.")
    event_date: str = Field(min_length=1, description="Date as provided by the customer")
    location: str = Field(min_length=1, description="City or venue location")
    guest_count: int = Field(ge=1, description="Expected number of guests")
    budget: float = Field(gt=0, description="Total budget in Indian rupees")
    services: list[str] = Field(min_length=1, description="Requested services such as venue, catering, decoration, photography")


class ExtractedEventCheck(BaseModel):
    """Structured classification + raw extracted fields for the Event Enquiry Agent."""
    request_kind: Literal["event_request", "question"] = Field(
        description=(
            "Use 'question' for greetings, general questions about Eventora, or advisory/budget "
            "suggestion questions (for example 'hi' or 'Suggest a birthday party budget for 100 guests'). "
            "Use 'event_request' when the customer is asking to organize, plan, book, or submit an event "
            "or providing missing details for an ongoing event request."
        )
    )
    customer_name: Optional[str] = Field(default=None, description="Customer's name if stated")
    event_type: Optional[str] = Field(default=None, description="Type of event if stated")
    event_date: Optional[str] = Field(default=None, description="Event date as stated by the customer")
    location: Optional[str] = Field(default=None, description="City or venue location if stated")
    guest_count: Optional[int] = Field(default=None, description="Expected number of guests if stated")
    budget: Optional[float] = Field(default=None, description="Total budget in numeric Indian rupees if stated")
    services: Optional[list[str]] = Field(default=None, description="Requested services list if stated, otherwise null or []")


class SupervisorDecision(BaseModel):
    next: Literal["sales", "marketing", "FINISH"]
    reason: str


extractor = llm.with_structured_output(ExtractedEventCheck)
supervisor_model = llm.with_structured_output(SupervisorDecision)


def _clean_text(value: Optional[str]) -> str:
    if value is None:
        return ""
    cleaned = str(value).strip()
    if cleaned.lower() in PLACEHOLDER_VALUES:
        return ""
    return cleaned


def validate_event_draft(draft: ExtractedEventCheck) -> tuple[Optional[EventRequest], str]:
    """Validate extracted fields and return a clear message if anything is missing or invalid."""
    missing: list[str] = []
    invalid: list[str] = []

    customer_name = _clean_text(draft.customer_name)
    event_type = _clean_text(draft.event_type)
    event_date = _clean_text(draft.event_date)
    location = _clean_text(draft.location)

    if not customer_name:
        missing.append("customer name")
    if not event_type:
        missing.append("event type")
    if not event_date:
        missing.append("event date")
    if not location:
        missing.append("location")

    if draft.guest_count is None:
        missing.append("guest count")
    elif draft.guest_count < 1:
        invalid.append(f"guest count ({draft.guest_count}) must be at least 1")

    if draft.budget is None:
        missing.append("budget")
    elif draft.budget <= 0:
        invalid.append(f"budget ({draft.budget}) must be greater than 0")

    cleaned_services: list[str] = []
    seen: set[str] = set()
    for item in draft.services or []:
        text = _clean_text(item)
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned_services.append(text)
    if not cleaned_services:
        missing.append("services")

    parts: list[str] = []
    if missing:
        parts.append("Missing details: " + ", ".join(missing) + ".")
    if invalid:
        parts.append("Invalid details: " + "; ".join(invalid) + ".")
    if parts:
        return None, " ".join(parts)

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


def sales(state: dict) -> dict:
    """Event Enquiry Agent: answers customer questions or extracts a validated event draft."""
    context_text = (state.get("enquiry_context") or "").strip()
    user_message = state["message"]
    if context_text:
        extractor_input = (
            f"Previous incomplete enquiry:\n{context_text}\n\n"
            f"Latest customer message:\n{user_message}"
        )
    else:
        extractor_input = user_message

    draft = extractor.invoke([
        SystemMessage(content=(
            "You are Eventora's Event Enquiry Agent. Classify the Latest customer message:\n"
            "- Use request_kind='question' for greetings ('hi', 'hello'), general questions about Eventora, "
            "or advisory questions like budget suggestions ('Suggest a birthday party budget for 100 guests').\n"
            "- Use request_kind='event_request' when the customer wants to organize/plan/submit an event "
            "(for example 'I want to organize a wedding...') or is providing missing details for the previous incomplete enquiry.\n"
            "If the Latest customer message is continuing the previous incomplete enquiry, combine details from both; "
            "if it is a new question or greeting, set request_kind='question'.\n"
            "Extract event fields ONLY from details explicitly stated by the customer: customer_name, "
            "event_type, event_date, location, guest_count, budget (numeric INR; convert '8 lakhs' to 800000), "
            "and services (list of strings, or null/[] if not stated). "
            "Never invent missing details. If the customer gives 0 or negative guests/budget, extract that exact number."
        )),
        HumanMessage(content=extractor_input),
    ])
    if isinstance(draft, dict):
        draft = ExtractedEventCheck(**draft)

    done = state.get("done", []) + ["sales"]

    if draft.request_kind == "question":
        answer = llm.invoke([
            SystemMessage(content=(
                "You are Eventora's helpful Event Enquiry Agent. Answer the customer's greeting or question clearly and concisely. "
                "Eventora helps plan weddings, birthdays, engagements, and corporate events (services such as venue, "
                "catering, decoration, and photography), and forwards approved requests to our Operations team for follow-up. "
                "If the customer asks for a budget suggestion, give a helpful, clearly labeled rough planning estimate range "
                "based on typical scope (venue, catering, decor, photography) while noting that exact vendor quotes are not live yet. "
                "If they want to submit an event request, invite them to share their name, event type, date, location, "
                "guest count, budget in INR, and needed services. Never claim any vendor booking or price is confirmed."
            )),
            HumanMessage(content=user_message),
        ])
        return {
            "event": None,
            "pending_enquiry": False,
            "reply": str(answer.content).strip(),
            "done": done,
        }

    validated, error = validate_event_draft(draft)
    if validated and not error:
        return {
            "event": validated.model_dump(),
            "pending_enquiry": False,
            "reply": "I prepared your event request for review.",
            "done": done,
        }

    return {
        "event": None,
        "pending_enquiry": True,
        "reply": (
            f"I need a few more details before submitting your request.\n{error}\n"
            "Please share your name, event type, date, location, guest count (at least 1), "
            "budget in INR (greater than 0), and requested services."
        ),
        "done": done,
    }


def marketing(state: dict) -> dict:
    """Event Marketing Agent: drafts promotional copy; it does not publish it."""
    response = llm.invoke([
        SystemMessage(content=(
            "You are Eventora's event marketing assistant. Draft a friendly, engaging social-media "
            "caption or promotional post based on the user's request. Do not claim an event, offer, "
            "discount, venue, or booking exists unless the user supplied that fact. Draft only; never publish."
        )),
        HumanMessage(content=state["message"]),
    ])
    text = str(response.content).strip()
    return {
        "post": text,
        "pending_enquiry": False,
        "reply": text,
        "done": state.get("done", []) + ["marketing"],
    }


def owner_approval(state: dict) -> dict:
    """Pause before the event request is saved."""
    decision = interrupt({"question": "Approve and save this event request?", "event": state["event"]})
    approved = str(decision).strip().lower() in {"yes", "y", "approve", "approved"}
    return {"approved": approved}


def operations(state: dict) -> dict:
    """Operations Agent: records the request only after explicit approval."""
    event = state.get("event")
    if not state.get("approved") or not event:
        return {
            "saved": False,
            "pending_enquiry": False,
            "reply": "The request could not be saved without approval and complete details. No vendor booking was made.",
            "done": state.get("done", []) + ["operations"],
        }

    was_saved = save_event_request(event)
    if not was_saved:
        return {
            "saved": False,
            "pending_enquiry": False,
            "reply": (
                f"An identical {event['event_type']} request for {event['customer_name']} on {event['event_date']} "
                f"in {event['location']} was already recorded earlier, so no duplicate entry was saved. "
                "This is not a confirmed vendor booking."
            ),
            "done": state.get("done", []) + ["operations"],
        }

    return {
        "saved": True,
        "pending_enquiry": False,
        "reply": (
            f"Your {event['event_type']} request for {event['event_date']} in {event['location']} "
            "has been recorded. An Eventora coordinator can follow up. This is not a confirmed vendor booking."
        ),
        "done": state.get("done", []) + ["operations"],
    }


def decline(state: dict) -> dict:
    return {
        "saved": False,
        "pending_enquiry": False,
        "reply": "The request was not approved. Eventora did not save it, and no vendor booking was made.",
    }
