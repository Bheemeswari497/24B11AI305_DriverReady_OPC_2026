"""Day 9 specialist agents: Enquiry/Extraction, Planning, Budget, Marketing, Approval, Operations, Decline."""
import re
import uuid
from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from tools import llm
from integrations.sheets_store import save_event
from integrations.email_service import send_event_confirmation, is_valid_email

PLACEHOLDER_VALUES = {
    "", "unknown", "n/a", "na", "none", "null", "tbd",
    "not specified", "not provided", "missing",
}

DATE_FORMATS = (
    "%d-%m-%Y",
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d %Y",
    "%b %d %Y",
)


class EventRequest(BaseModel):
    customer_name: str = Field(min_length=1, description="Customer's name")
    event_type: str = Field(min_length=1, description="Event type")
    event_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="Event date in ISO YYYY-MM-DD format")
    location: str = Field(min_length=1, description="City or venue location")
    guest_count: int = Field(ge=1, description="Expected number of guests")
    budget_inr: int | float = Field(gt=0, description="Total budget in Indian rupees")
    services: list[str] = Field(default_factory=list, description="Optional requested services")
    customer_email: Optional[str] = Field(default=None, description="Optional customer email address")


class ExtractedEventCheck(BaseModel):
    """Structured classification + raw extracted fields for natural-language messages."""
    request_kind: Literal["event_request", "question"] = Field(
        description=(
            "Use 'question' for greetings, general questions about Eventora, or advisory budget questions. "
            "Use 'event_request' when the customer submits or updates event details."
        )
    )
    customer_name: Optional[str] = Field(default=None, description="Customer's name if explicitly stated")
    event_type: Optional[str] = Field(default=None, description="Type of event if explicitly stated")
    event_date: Optional[str] = Field(default=None, description="Event date if explicitly stated")
    location: Optional[str] = Field(default=None, description="City or venue location if explicitly stated")
    guest_count: Optional[int] = Field(default=None, description="Expected number of guests if explicitly stated")
    budget_inr: Optional[float] = Field(default=None, description="Exact total budget in INR if explicitly stated")
    services: Optional[list[str]] = Field(default=None, description="Requested services if explicitly stated, else null or []")
    customer_email: Optional[str] = Field(default=None, description="Customer email address if explicitly stated")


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


def _extract_email_from_text(text: str) -> Optional[str]:
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text or "")
    return match.group(0) if match else None


def parse_event_date(raw: Optional[str]) -> Optional[str]:
    """Parse DD-MM-YYYY, ISO YYYY-MM-DD, and readable dates into ISO YYYY-MM-DD."""
    text = _clean_text(raw)
    if not text:
        return None
    normalized = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text, flags=re.IGNORECASE)
    normalized = normalized.replace(",", " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(normalized, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def format_display_date(iso_date: str) -> str:
    """Format ISO YYYY-MM-DD into a readable date like '27 December 2026'."""
    try:
        dt = datetime.strptime(iso_date, "%Y-%m-%d")
        return f"{dt.day} {dt.strftime('%B %Y')}"
    except ValueError:
        return iso_date


def parse_inr_amount(raw) -> Optional[int | float]:
    """Parse numeric INR budgets without falsely multiplying plain numbers into lakhs."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        num = float(raw)
        return int(num) if num.is_integer() else round(num, 2)

    text = _clean_text(str(raw))
    if not text:
        return None
    cleaned = text.lower().replace(",", "").replace("₹", "").replace("inr", "").replace("rs.", "").replace("rs", "").strip()

    lakh_match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)", cleaned)
    if lakh_match:
        val = float(lakh_match.group(1)) * 100_000
        return int(val) if val.is_integer() else round(val, 2)

    crore_match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(?:crore|crores|cr)", cleaned)
    if crore_match:
        val = float(crore_match.group(1)) * 10_000_000
        return int(val) if val.is_integer() else round(val, 2)

    k_match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*k", cleaned)
    if k_match:
        val = float(k_match.group(1)) * 1_000
        return int(val) if val.is_integer() else round(val, 2)

    num_match = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:\s*/-)?", cleaned)
    if num_match:
        val = float(num_match.group(1))
        return int(val) if val.is_integer() else round(val, 2)

    return None


def format_inr(amount: int | float) -> str:
    """Format an amount in Indian rupee grouping, e.g. 100000 -> '₹1,00,000'."""
    num = float(amount)
    sign = "-" if num < 0 else ""
    num = abs(num)
    whole = int(num)
    frac = round(num - whole, 2)
    s = str(whole)
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last3
    else:
        formatted = s
    if frac > 0:
        return f"{sign}₹{formatted}{f'{frac:.2f}'[1:]}"
    return f"{sign}₹{formatted}"


def parse_guest_count(raw) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    text = _clean_text(str(raw)).lower().replace(",", "")
    match = re.fullmatch(r"(-?\d+)\s*(?:guests?|people|pax)?", text)
    return int(match.group(1)) if match else None


def _parse_services_list(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        items = raw
    else:
        items = re.split(r"[,;]+", str(raw))
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = _clean_text(str(item))
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
    return cleaned


LABEL_ALIASES = {
    "name": "customer_name",
    "customer": "customer_name",
    "customer name": "customer_name",
    "event": "event_type",
    "event type": "event_type",
    "type": "event_type",
    "date": "event_date",
    "event date": "event_date",
    "location": "location",
    "city": "location",
    "venue": "location",
    "guests": "guest_count",
    "guest": "guest_count",
    "guest count": "guest_count",
    "budget": "budget_inr",
    "budget in inr": "budget_inr",
    "budget inr": "budget_inr",
    "services": "services",
    "service": "services",
    "email": "customer_email",
    "customer email": "customer_email",
}


def parse_labelled_input(text: str) -> Optional[dict]:
    """Parse key: value lines such as 'Name: Bheem' or 'Services: catering, decor'."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return None
    parsed: dict = {}
    matched_lines = 0
    for line in lines:
        if ":" not in line:
            continue
        key_raw, val_raw = line.split(":", 1)
        field = LABEL_ALIASES.get(key_raw.strip().lower())
        if not field:
            continue
        matched_lines += 1
        val = val_raw.strip()
        if field == "guest_count":
            g = parse_guest_count(val)
            parsed["guest_count"] = g if g is not None else val
        elif field == "budget_inr":
            b = parse_inr_amount(val)
            parsed["budget_inr"] = b if b is not None else val
        elif field == "services":
            parsed["services"] = _parse_services_list(val)
        elif field == "customer_email":
            parsed["customer_email"] = val
        else:
            parsed[field] = val
    return parsed if matched_lines > 0 else None


def parse_six_line_input(text: str) -> Optional[dict]:
    """Deterministically parse fixed 6-line unlabelled input:
    1. Name, 2. Event type, 3. Date, 4. Location, 5. Guest count, 6. Budget in INR.
    Optional line 7/8 can supply services or email.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 6 or len(lines) > 8:
        return None
    # Do not steal labelled lines or conversational questions.
    if any(":" in ln and ln.split(":", 1)[0].strip().lower() in LABEL_ALIASES for ln in lines[:6]):
        return None
    if any("?" in ln for ln in lines[:6]):
        return None

    guests = parse_guest_count(lines[4])
    budget = parse_inr_amount(lines[5])
    date_iso = parse_event_date(lines[2])
    # Require at least two structural signals (e.g. date/guests/budget) or exact 6 lines
    if len(lines) > 6 and date_iso is None and guests is None and budget is None:
        return None

    parsed: dict = {
        "customer_name": lines[0],
        "event_type": lines[1],
        "event_date": date_iso if date_iso is not None else lines[2],
        "location": lines[3],
        "guest_count": guests if guests is not None else lines[4],
        "budget_inr": budget if budget is not None else lines[5],
        "services": [],
        "customer_email": None,
    }
    for extra in lines[6:]:
        if "@" in extra and not parsed["customer_email"]:
            parsed["customer_email"] = extra
        else:
            parsed["services"].extend(_parse_services_list(extra))
    return parsed


def is_structured_event_input(text: str) -> bool:
    """Check if text is deterministic 6-line or labelled event input."""
    return parse_six_line_input(text) is not None or parse_labelled_input(text) is not None


def merge_draft_fields(existing: dict, updates: dict) -> dict:
    """Merge new non-empty fields onto an active draft without losing valid existing fields."""
    merged = dict(existing or {})
    for key, value in (updates or {}).items():
        if key == "services":
            if value:
                existing_services = _parse_services_list(merged.get("services"))
                for s in _parse_services_list(value):
                    if s.lower() not in {x.lower() for x in existing_services}:
                        existing_services.append(s)
                merged["services"] = existing_services
        elif key == "customer_email":
            if _clean_text(value):
                merged["customer_email"] = _clean_text(value)
        elif value is not None and str(value).strip() != "":
            merged[key] = value
    return merged


def validate_draft_dict(draft: dict, raw_text: str = "") -> tuple[Optional[EventRequest], str]:
    """Validate a raw draft dict into EventRequest; services and customer_email are optional."""
    missing: list[str] = []
    invalid: list[str] = []

    customer_name = _clean_text(draft.get("customer_name"))
    event_type = _clean_text(draft.get("event_type"))
    location = _clean_text(draft.get("location"))

    raw_date = draft.get("event_date")
    iso_date = parse_event_date(raw_date)

    raw_guests = draft.get("guest_count")
    guests = parse_guest_count(raw_guests)

    raw_budget = draft.get("budget_inr", draft.get("budget"))
    budget = parse_inr_amount(raw_budget)

    if not customer_name:
        missing.append("name")
    if not event_type:
        missing.append("event type")
    if not _clean_text(raw_date):
        missing.append("date")
    elif iso_date is None:
        invalid.append(f"date '{raw_date}' must be DD-MM-YYYY or YYYY-MM-DD (for example 27-12-2026)")
    if not location:
        missing.append("location")

    if raw_guests is None or str(raw_guests).strip() == "":
        missing.append("guest count")
    elif guests is None or guests < 1:
        invalid.append(f"guest count ({raw_guests}) must be a positive whole number")

    if raw_budget is None or str(raw_budget).strip() == "":
        missing.append("budget in INR")
    elif budget is None or budget <= 0:
        invalid.append(f"budget ({raw_budget}) must be a positive INR amount")

    services = _parse_services_list(draft.get("services"))

    candidate_email = _clean_text(draft.get("customer_email")) or (_extract_email_from_text(raw_text) or "")
    validated_email: Optional[str] = None
    if candidate_email:
        if is_valid_email(candidate_email):
            validated_email = candidate_email
        else:
            invalid.append(f"customer email ({candidate_email}) is not valid")

    parts: list[str] = []
    if missing:
        parts.append("Missing: " + ", ".join(missing) + ".")
    if invalid:
        parts.append("Invalid: " + "; ".join(invalid) + ".")
    if parts:
        return None, " ".join(parts)

    try:
        validated = EventRequest(
            customer_name=customer_name,
            event_type=event_type,
            event_date=iso_date,  # type: ignore[arg-type]
            location=location,
            guest_count=guests,   # type: ignore[arg-type]
            budget_inr=budget,    # type: ignore[arg-type]
            services=services,
            customer_email=validated_email,
        )
        return validated, ""
    except ValidationError as exc:
        return None, f"Invalid event details: {exc.errors()[0]['msg']}."


def _try_single_field_update(user_message: str, existing_draft: dict) -> Optional[dict]:
    """Parse a quick one-line edit or missing value when an active draft already exists."""
    if not existing_draft:
        return None
    text = user_message.strip()
    if not text or "\n" in text:
        return None

    if "@" in text and " " not in text:
        return {"customer_email": text}
    date_iso = parse_event_date(text)
    if date_iso:
        return {"event_date": date_iso}
    guests = parse_guest_count(text)
    if guests is not None and not existing_draft.get("guest_count"):
        return {"guest_count": guests}
    budget = parse_inr_amount(text)
    if budget is not None and existing_draft.get("guest_count") and not existing_draft.get("budget_inr"):
        return {"budget_inr": budget}
    return None


def sales(state: dict) -> dict:
    """Event Enquiry Agent: parses 6-line, labelled, or natural-language event requests cleanly."""
    user_message = state["message"].strip()
    existing_draft = dict(state.get("draft_fields") or {})
    done = state.get("done", []) + ["sales"]

    six_line = parse_six_line_input(user_message)
    labelled = parse_labelled_input(user_message) if six_line is None else None
    single_edit = _try_single_field_update(user_message, existing_draft) if (six_line is None and labelled is None) else None

    if six_line is not None:
        # Fresh 6-line submission replaces any stale draft fields completely.
        candidate_draft = six_line
        raw_email_source = user_message
    elif labelled is not None:
        candidate_draft = merge_draft_fields(existing_draft, labelled)
        raw_email_source = user_message
    elif single_edit is not None:
        candidate_draft = merge_draft_fields(existing_draft, single_edit)
        raw_email_source = user_message
    else:
        context_lines = [f"{k}: {v}" for k, v in existing_draft.items() if v not in (None, "", [])]
        if context_lines:
            extractor_input = (
                "Current active draft fields:\n" + "\n".join(context_lines)
                + f"\n\nLatest customer message:\n{user_message}"
            )
        else:
            extractor_input = user_message

        extracted = extractor.invoke([
            SystemMessage(content=(
                "You are Eventora's Event Enquiry Agent. Classify the Latest customer message:\n"
                "- Use request_kind='question' for greetings ('hi', 'hello'), general questions about Eventora, "
                "or advisory budget questions.\n"
                "- Use request_kind='event_request' when the customer submits or updates event details.\n"
                "Extract ONLY fields explicitly stated by the customer: customer_name, event_type, event_date, "
                "location, guest_count, budget_inr (exact numeric INR; never multiply 100000 into lakhs; "
                "only multiply '8 lakhs' -> 800000), services (optional list), and customer_email (optional). "
                "Never invent missing details, services, or emails."
            )),
            HumanMessage(content=extractor_input),
        ])
        if isinstance(extracted, dict):
            extracted = ExtractedEventCheck(**extracted)

        if extracted.request_kind == "question" and not existing_draft:
            answer = llm.invoke([
                SystemMessage(content=(
                    "You are Eventora's friendly Event Enquiry Agent. Answer the customer's greeting or question concisely. "
                    "To submit a request, invite them to send 6 lines (Name, Event type, Date, Location, Guest count, Budget in INR). "
                    "Never invent prices, services, or claim a booking is confirmed."
                )),
                HumanMessage(content=user_message),
            ])
            return {
                "event": None,
                "draft_fields": {},
                "pending_enquiry": False,
                "reply": str(answer.content).strip(),
                "done": done,
            }

        updates = {
            "customer_name": _clean_text(extracted.customer_name) or None,
            "event_type": _clean_text(extracted.event_type) or None,
            "event_date": _clean_text(extracted.event_date) or None,
            "location": _clean_text(extracted.location) or None,
            "guest_count": extracted.guest_count,
            "budget_inr": extracted.budget_inr,
            "services": extracted.services or [],
            "customer_email": _clean_text(extracted.customer_email) or None,
        }
        candidate_draft = merge_draft_fields(existing_draft, updates)
        raw_email_source = user_message

    validated, error = validate_draft_dict(candidate_draft, raw_text=raw_email_source)
    if validated and not error:
        event_data = validated.model_dump()
        event_id = state.get("event_id") or f"EVT-{uuid.uuid4().hex[:8].upper()}"
        event_data["event_id"] = event_id
        return {
            "event": event_data,
            "event_id": event_id,
            "draft_fields": event_data,
            "pending_enquiry": False,
            "done": done,
        }

    # Keep only valid partial fields in draft_fields for follow-up edits.
    preserved: dict = {}
    if _clean_text(candidate_draft.get("customer_name")):
        preserved["customer_name"] = _clean_text(candidate_draft.get("customer_name"))
    if _clean_text(candidate_draft.get("event_type")):
        preserved["event_type"] = _clean_text(candidate_draft.get("event_type"))
    iso_d = parse_event_date(candidate_draft.get("event_date"))
    if iso_d:
        preserved["event_date"] = iso_d
    if _clean_text(candidate_draft.get("location")):
        preserved["location"] = _clean_text(candidate_draft.get("location"))
    g = parse_guest_count(candidate_draft.get("guest_count"))
    if g is not None and g >= 1:
        preserved["guest_count"] = g
    b = parse_inr_amount(candidate_draft.get("budget_inr", candidate_draft.get("budget")))
    if b is not None and b > 0:
        preserved["budget_inr"] = b
    s = _parse_services_list(candidate_draft.get("services"))
    if s:
        preserved["services"] = s
    em = _clean_text(candidate_draft.get("customer_email")) or (_extract_email_from_text(raw_email_source) or "")
    if em and is_valid_email(em):
        preserved["customer_email"] = em

    event_id = state.get("event_id") or f"EVT-{uuid.uuid4().hex[:8].upper()}"
    return {
        "event": None,
        "event_id": event_id,
        "draft_fields": preserved,
        "pending_enquiry": True,
        "reply": f"{error}\nPlease send only the missing or corrected detail(s) (or /new to restart).",
        "done": done,
    }


def planning_agent(state: dict) -> dict:
    """Planning Agent: creates a concise initial event plan for the validated event."""
    event = dict(state["event"])
    services_text = ", ".join(event.get("services") or []) or "general event setup (no specific services listed)"
    response = llm.invoke([
        SystemMessage(content=(
            "You are Eventora's Planning Agent. Write a concise 3-bullet initial event plan tailored to the "
            "customer's event details. Do not invent vendor names, confirm bookings, or alter any customer numbers."
        )),
        HumanMessage(content=(
            f"Customer: {event['customer_name']}\n"
            f"Event: {event['event_type']} on {event['event_date']} in {event['location']}\n"
            f"Guests: {event['guest_count']}\n"
            f"Budget: {format_inr(event['budget_inr'])}\n"
            f"Services requested: {services_text}"
        )),
    ])
    plan_text = str(response.content).strip()
    event["event_plan"] = plan_text
    return {
        "event": event,
        "event_plan": plan_text,
        "done": state.get("done", []) + ["planning"],
    }


def budget_agent(state: dict) -> dict:
    """Budget Agent: prepares a concise INR budget outline and confirmation reply."""
    event = dict(state["event"])
    services_text = ", ".join(event.get("services") or []) or "general celebration essentials"
    response = llm.invoke([
        SystemMessage(content=(
            "You are Eventora's Budget Agent. Provide a concise 3-line INR budget allocation estimate staying "
            "within the customer's total budget. Clearly treat it as an estimate only, never a confirmed vendor quote."
        )),
        HumanMessage(content=(
            f"Event: {event['event_type']} for {event['guest_count']} guests in {event['location']}\n"
            f"Total Budget: {format_inr(event['budget_inr'])}\n"
            f"Services: {services_text}"
        )),
    ])
    budget_summary = str(response.content).strip()
    event["estimated_quote"] = f"{format_inr(event['budget_inr'])} (Initial estimate)"
    event["budget_summary"] = budget_summary

    display_date = format_display_date(event["event_date"])
    budget_text = format_inr(event["budget_inr"])
    reply = (
        f"Thanks, {event['customer_name']}! Your {event['event_type']} request for {display_date} "
        f"in {event['location']} has been received.\n\n"
        f"Guests: {event['guest_count']}\n"
        f"Budget: {budget_text}\n\n"
        "I am preparing your event plan and sending it for manager review."
    )
    return {
        "event": event,
        "budget_summary": budget_summary,
        "reply": reply,
        "done": state.get("done", []) + ["budgeting"],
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
    """Operations Agent: persists approved request to Sheets/CSV and sends notifications."""
    event = state.get("event")
    if not state.get("approved") or not event:
        return {
            "saved": False,
            "pending_enquiry": False,
            "reply": "The request could not be saved without manager approval and complete details. No vendor booking was made.",
            "done": state.get("done", []) + ["operations"],
        }

    if state.get("saved"):
        return {
            "saved": True,
            "pending_enquiry": False,
            "reply": (
                f"Event request {event.get('event_id', '')} was already recorded earlier. "
                "No duplicate record was added, and this is not a confirmed vendor booking."
            ),
            "done": state.get("done", []) + ["operations"],
        }

    # Verify core fields match the active validated event object before persisting or emailing.
    event_id = str(event.get("event_id") or state.get("event_id") or "").strip()
    if not event_id:
        event_id = f"EVT-{uuid.uuid4().hex[:8].upper()}"

    budget_val = event.get("budget_inr", event.get("budget", 0))
    record = {
        "event_id": event_id,
        "customer_name": event["customer_name"],
        "event_type": event["event_type"],
        "event_date": event["event_date"],
        "location": event["location"],
        "guest_count": event["guest_count"],
        "budget_inr": budget_val,
        "budget": f"{float(budget_val):.2f}",
        "services": ", ".join(event.get("services", [])) if isinstance(event.get("services"), list) else str(event.get("services", "")),
        "estimated_quote": event.get("estimated_quote") or f"{format_inr(budget_val)} (Estimate only)",
        "event_plan": event.get("event_plan", ""),
        "approval_status": "APPROVED",
        "customer_email": event.get("customer_email") or "",
    }

    storage_result = save_event(record)
    storage_backend = storage_result.get("backend", "saved")
    email_result = send_event_confirmation(record, storage_backend=storage_backend)

    email_notes: list[str] = []
    if email_result.get("sent"):
        email_notes.append(f"Quotation email sent to {record['customer_email']}.")
    elif email_result.get("status") == "skipped_missing_email":
        email_notes.append("No customer email provided.")
    else:
        email_notes.append(f"Customer email not sent ({email_result.get('detail', 'unavailable')}).")

    if email_result.get("owner_sent"):
        email_notes.append("Manager notification email sent.")
    elif email_result.get("owner_status") not in {"skipped_missing_owner_email"}:
        email_notes.append(f"Manager email not sent ({email_result.get('owner_detail', 'unavailable')}).")

    email_note = " " + " ".join(email_notes)
    display_date = format_display_date(record["event_date"])

    if not storage_result.get("saved") and storage_backend == "duplicate_skipped":
        reply = (
            f"Event request {record['event_id']} for {record['customer_name']} was already recorded earlier, "
            "so no duplicate entry was saved. This is not a confirmed vendor booking."
        )
    else:
        reply = (
            f"Approved! {record['customer_name']}'s {record['event_type']} request ({record['event_id']}) "
            f"for {display_date} in {record['location']} has been recorded ({storage_backend})."
            f"{email_note} An Eventora coordinator will follow up. This is not a confirmed vendor booking."
        )

    return {
        "saved": True,
        "storage_backend": storage_backend,
        "email_status": email_result.get("status"),
        "owner_email_status": email_result.get("owner_status"),
        "pending_enquiry": False,
        "reply": reply,
        "done": state.get("done", []) + ["operations"],
    }


def decline(state: dict) -> dict:
    """Decline path: never saves as approved and never sends an approval confirmation email."""
    event = state.get("event") or {}
    event_id = event.get("event_id", "")
    prefix = f"Event request {event_id} was not approved." if event_id else "The request was not approved."
    return {
        "saved": False,
        "email_status": "not_sent_declined",
        "owner_email_status": "not_sent_declined",
        "pending_enquiry": False,
        "reply": f"{prefix} Eventora did not save it as approved, no confirmation email was sent, and no vendor booking was made.",
    }
