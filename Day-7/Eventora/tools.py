import csv
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Resolve paths relative to this file so running from any folder works consistently.
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "your_actual_key"}
api_key = (os.getenv("GROQ_API_KEY") or "").strip()
if api_key in PLACEHOLDER_KEYS:
    raise RuntimeError(
        "GROQ_API_KEY is missing or still set to a placeholder. "
        "Copy .env.example to .env inside Day-7/Eventora and add your real Groq API key. "
        "Never commit or upload .env to GitHub."
    )

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0.2,
    max_retries=3,
)

DATA_FILE = BASE_DIR / "data" / "event_requests.csv"
FIELDS = [
    "customer_name", "event_type", "event_date", "location",
    "guest_count", "budget", "services",
]


def _normalize_row(event: dict) -> dict[str, str]:
    """Convert an event dictionary into consistent string fields for CSV storage."""
    services = event.get("services", [])
    if isinstance(services, list):
        services_text = ", ".join(str(item).strip() for item in services if str(item).strip())
    else:
        services_text = str(services).strip()

    budget_value = event.get("budget", "")
    try:
        budget_text = f"{float(budget_value):.2f}"
    except (TypeError, ValueError):
        budget_text = str(budget_value).strip()

    return {
        "customer_name": str(event.get("customer_name", "")).strip(),
        "event_type": str(event.get("event_type", "")).strip(),
        "event_date": str(event.get("event_date", "")).strip(),
        "location": str(event.get("location", "")).strip(),
        "guest_count": str(event.get("guest_count", "")).strip(),
        "budget": budget_text,
        "services": services_text,
    }


def _row_signature(row: dict[str, str]) -> tuple[str, ...]:
    """Build a case-insensitive signature to detect duplicate event requests."""
    return tuple(str(row.get(field, "")).strip().lower() for field in FIELDS)


def save_event_request(event: dict, path: Path = DATA_FILE) -> bool:
    """Append one human-approved event request to CSV unless an identical entry exists.

    Returns True when a new row is written, or False if it was skipped as a duplicate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    row = _normalize_row(event)
    target_signature = _row_signature(row)

    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as existing_file:
            reader = csv.DictReader(existing_file)
            for existing_row in reader:
                if _row_signature(existing_row) == target_signature:
                    return False

    needs_header = (not path.exists()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
    return True
