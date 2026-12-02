import csv
import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Resolve paths relative to Day-8/Eventora so running from any folder works consistently.
BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)
load_dotenv()

logger = logging.getLogger(__name__)

PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "your_actual_key"}
api_key = (os.getenv("GROQ_API_KEY") or "").strip()
if api_key in PLACEHOLDER_KEYS:
    if not ENV_FILE.exists():
        raise RuntimeError(
            f"GROQ_API_KEY is missing and {ENV_FILE} was not found. "
            "Copy Day-8/Eventora/.env.example to Day-8/Eventora/.env and enter your real Groq API key manually. "
            "Never hardcode or upload .env to GitHub."
        )
    raise RuntimeError(
        f"GROQ_API_KEY is missing or still set to a placeholder in {ENV_FILE}. "
        "Open Day-8/Eventora/.env and replace 'your_groq_api_key_here' with your real Groq API key. "
        "Never hardcode or upload .env to GitHub."
    )

GROQ_MODEL = (os.getenv("GROQ_MODEL") or "").strip() or "openai/gpt-oss-20b"

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0.2,
    max_retries=3,
    api_key=api_key,
)

DATA_FILE = BASE_DIR / "data" / "event_requests.csv"
FIELDS = ["customer_name", "event_type", "event_date", "location", "guest_count", "budget", "services"]


def _normalize_row(event: dict) -> dict[str, str]:
    """Normalize event fields into consistent strings for CSV persistence."""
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
    """Create a case-insensitive signature to avoid saving duplicate requests."""
    return tuple(str(row.get(field, "")).strip().lower() for field in FIELDS)


def save_event_request(event: dict, path: Path = DATA_FILE) -> bool:
    """Save an approved event request unless an identical entry already exists.

    Returns True if a new row was written, or False if skipped as a duplicate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    row = _normalize_row(event)
    target_signature = _row_signature(row)

    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as existing_file:
            reader = csv.DictReader(existing_file)
            for existing_row in reader:
                if _row_signature(existing_row) == target_signature:
                    logger.info("operations: skipped duplicate event request (%s)", row.get("event_type", "event"))
                    return False

    needs_header = (not path.exists()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
    logger.info("operations: saved approved event request (%s)", row.get("event_type", "event"))
    return True
