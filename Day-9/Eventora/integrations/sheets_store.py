"""Google Sheets storage adapter with service account validation, deduplication, and CSV fallback."""
import csv
import json
import logging
import os
from pathlib import Path

log = logging.getLogger("eventora")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = BASE_DIR / "data" / "events.csv"
CREDENTIALS_PATH = BASE_DIR / "credentials.json"

REQUIRED_SERVICE_ACCOUNT_FIELDS = (
    "type",
    "project_id",
    "private_key_id",
    "private_key",
    "client_email",
    "client_id",
    "token_uri",
)

FIELDS = [
    "event_id",
    "customer_name",
    "event_type",
    "event_date",
    "location",
    "guest_count",
    "budget",
    "services",
    "estimated_quote",
    "approval_status",
]


def validate_service_account_json(path: Path = CREDENTIALS_PATH) -> tuple[bool, str]:
    """Validate that credentials.json is a valid Google Service Account JSON file.

    Never logs or returns secret values such as private_key.
    """
    if not path.exists():
        return False, f"Credentials file not found at {path}."

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Could not parse credentials JSON ({type(exc).__name__})."

    if not isinstance(data, dict):
        return False, "Credentials file must contain a JSON object."

    if ("installed" in data or "web" in data) and data.get("type") != "service_account":
        return (
            False,
            "Wrong credentials file: found an OAuth 2.0 client JSON ('installed'/'web') instead of a "
            "Google Service Account key. Create a Service Account JSON key in Google Cloud Console "
            "(containing type='service_account', client_email, token_uri, and private_key).",
        )

    if data.get("type") != "service_account":
        return (
            False,
            "Invalid credentials file: 'type' must be 'service_account'.",
        )

    missing = [
        field for field in REQUIRED_SERVICE_ACCOUNT_FIELDS
        if not isinstance(data.get(field), str) or not data.get(field, "").strip()
    ]
    if missing:
        return (
            False,
            "Service account JSON is missing required field(s): " + ", ".join(missing) + ".",
        )

    return True, "Valid service account credentials."


def _format_services(services) -> str:
    if isinstance(services, list):
        return ", ".join(str(item).strip() for item in services if str(item).strip())
    return str(services or "").strip()


def _normalize_record(event: dict) -> dict[str, str]:
    budget_raw = event.get("budget_inr", event.get("budget", ""))
    try:
        budget_text = f"{float(budget_raw):.2f}"
    except (TypeError, ValueError):
        budget_text = str(budget_raw).strip()

    return {
        "event_id": str(event.get("event_id", "")).strip(),
        "customer_name": str(event.get("customer_name", "")).strip(),
        "event_type": str(event.get("event_type", "")).strip(),
        "event_date": str(event.get("event_date", "")).strip(),
        "location": str(event.get("location", "")).strip(),
        "guest_count": str(event.get("guest_count", "")).strip(),
        "budget": budget_text,
        "services": _format_services(event.get("services", "")),
        "estimated_quote": str(event.get("estimated_quote", "")).strip(),
        "approval_status": str(event.get("approval_status", "")).strip().upper(),
    }


def _is_duplicate_in_csv(record: dict[str, str], csv_path: Path) -> bool:
    """Prevent duplicate storage for the exact same event_id (e.g. callback retry)."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return False
    target_id = record["event_id"].lower()
    if not target_id:
        return False
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            existing_id = str(row.get("event_id", "")).strip().lower()
            if existing_id == target_id:
                return True
    return False


def _is_duplicate_in_sheet(record: dict[str, str], existing_rows: list[list[str]]) -> bool:
    """Prevent duplicate rows in Google Sheets for the same event_id."""
    if len(existing_rows) <= 1:
        return False
    target_id = record["event_id"].lower()
    if not target_id:
        return False
    for row in existing_rows[1:]:
        if not row:
            continue
        existing_id = str(row[0]).strip().lower()
        if existing_id == target_id:
            return True
    return False


def save_event_csv(event: dict, path: str | Path = DEFAULT_CSV_PATH) -> bool:
    """Append an approved event to the CSV fallback unless already recorded."""
    csv_path = Path(path)
    if not csv_path.is_absolute():
        csv_path = BASE_DIR / csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    record = _normalize_record(event)
    if record["approval_status"] != "APPROVED":
        return False
    if _is_duplicate_in_csv(record, csv_path):
        log.info("Skipped duplicate CSV record for event %s", record.get("event_id", ""))
        return False

    needs_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerow({key: record.get(key, "") for key in FIELDS})
    log.info("Saved event %s to CSV fallback", record.get("event_id", ""))
    return True


def _fallback_save(record: dict[str, str], csv_path: str | Path, reason: str) -> dict:
    wrote = save_event_csv(record, path=csv_path)
    if not wrote:
        return {"saved": False, "backend": "duplicate_skipped", "sheets_error": reason}
    return {"saved": True, "backend": "csv_fallback", "sheets_error": reason}


def save_event(event: dict, csv_path: str | Path = DEFAULT_CSV_PATH) -> dict:
    """Save an approved event to Google Sheets, falling back to CSV if unavailable."""
    record = _normalize_record(event)
    if record["approval_status"] != "APPROVED":
        return {
            "saved": False,
            "backend": "skipped_not_approved",
            "reason": "Only approved event requests can be persisted.",
        }

    sheet_id = (os.getenv("SHEET_ID") or "").strip()
    if not sheet_id:
        reason = "SHEET_ID is not configured in Day-9/Eventora/.env."
        log.warning("Google Sheets skipped (%s); using CSV fallback", reason)
        return _fallback_save(record, csv_path, reason)

    creds_ok, creds_reason = validate_service_account_json(CREDENTIALS_PATH)
    if not creds_ok:
        log.warning("Google Sheets credentials invalid (%s); using CSV fallback", creds_reason)
        return _fallback_save(record, csv_path, creds_reason)

    try:
        import gspread
        from google.oauth2.service_account import Credentials

        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ]
        credentials = Credentials.from_service_account_file(str(CREDENTIALS_PATH), scopes=scopes)
        client = gspread.authorize(credentials)
        sheet = client.open_by_key(sheet_id).sheet1

        existing_rows = sheet.get_all_values()
        if not existing_rows:
            sheet.append_row(FIELDS)
        elif _is_duplicate_in_sheet(record, existing_rows):
            log.info("Skipped duplicate Google Sheets record for event %s", record["event_id"])
            return {"saved": False, "backend": "duplicate_skipped"}

        sheet.append_row([str(record.get(key, "")) for key in FIELDS])
        log.info("Saved event %s to Google Sheets", record.get("event_id", ""))
        return {"saved": True, "backend": "google_sheets"}
    except Exception as exc:
        reason = f"Google Sheets API error ({type(exc).__name__})."
        log.warning("Google Sheets failed (%s); saving event to CSV fallback", type(exc).__name__)
        return _fallback_save(record, csv_path, reason)
