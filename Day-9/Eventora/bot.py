"""Telegram front door connected to the Day 8/Day 9 Eventora LangGraph multi-agent system."""
import asyncio
import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv
    from telegram import Bot, Update, InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.error import InvalidToken, NetworkError, TimedOut
    from telegram.ext import Application, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
    from telegram.request import HTTPXRequest
except ModuleNotFoundError as exc:
    expected_python = BASE_DIR / ".venv" / "Scripts" / "python.exe"
    print(f"\nMissing dependency '{exc.name}' in interpreter: {sys.executable}")
    print(f"Run Eventora Day 9 using its dedicated virtual environment:\n  {expected_python} {Path(__file__).name}")
    sys.exit(1)

# Always load .env strictly from Day-9/Eventora (never from Day-8).
load_dotenv(BASE_DIR / ".env", override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(BASE_DIR / "team.log", encoding="utf-8"), logging.StreamHandler()],
)
# Prevent httpx/httpcore/telegram internals from logging URLs or tokens into team.log.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.CRITICAL)
logging.getLogger("telegram.ext").setLevel(logging.CRITICAL)

log = logging.getLogger("eventora")

TELEGRAM_CONNECT_TIMEOUT = 20.0
TELEGRAM_READ_TIMEOUT = 30.0
TELEGRAM_WRITE_TIMEOUT = 30.0
TELEGRAM_POOL_TIMEOUT = 10.0
TELEGRAM_POLL_TIMEOUT = 30
TELEGRAM_GET_UPDATES_READ_TIMEOUT = 45.0  # Must exceed TELEGRAM_POLL_TIMEOUT
TELEGRAM_STARTUP_MAX_RETRIES = 3
TELEGRAM_RETRY_BASE_DELAY = 1.5
TELEGRAM_BOOTSTRAP_RETRIES = 3

PENDING_FILE = BASE_DIR / "data" / "pending_approvals.json"
approval_lock = asyncio.Lock()
# Isolated per-chat active draft state: chat_id -> {"thread_id": str, "draft_fields": dict, "event_id": str}
customer_sessions: dict[int, dict] = {}


def get_owner_chat_id() -> int:
    """Safely parse OWNER_CHAT_ID from environment variables."""
    raw = (os.environ.get("OWNER_CHAT_ID") or "").strip()
    try:
        return int(raw) if raw else 0
    except ValueError:
        return 0


class PendingApprovalStore:
    """JSON-backed pending approval registry (note: InMemorySaver graph checkpoints expire on restart)."""

    def __init__(self, path: Path = PENDING_FILE):
        self.path = path

    def _load(self) -> dict[str, dict]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def put(self, thread_id: str, customer_chat_id: int, event_id: str = "") -> None:
        data = self._load()
        data[thread_id] = {
            "customer_chat_id": int(customer_chat_id),
            "event_id": event_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save(data)

    def pop(self, thread_id: str) -> dict | None:
        data = self._load()
        entry = data.pop(thread_id, None)
        if entry is not None:
            self._save(data)
        return entry

    def get(self, thread_id: str) -> dict | None:
        return self._load().get(thread_id)


pending_store = PendingApprovalStore()

try:
    from agents import format_display_date, format_inr, parse_six_line_input
    from team import graph
    from tools import validate_env
except RuntimeError as exc:
    graph = None  # type: ignore[assignment]
    _startup_config_error = str(exc)
    format_display_date = lambda d: d  # type: ignore[assignment]
    format_inr = lambda a: f"₹{a}"  # type: ignore[assignment]
    parse_six_line_input = lambda _t: None  # type: ignore[assignment]
else:
    _startup_config_error = ""


def _ensure_graph():
    if graph is None:
        raise RuntimeError(_startup_config_error or "Eventora graph is not initialized.")
    return graph


def run_team(payload, thread_id: str) -> dict:
    """Invoke or resume the Day 8/Day 9 Eventora LangGraph workflow for a given thread_id."""
    compiled_graph = _ensure_graph()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    result = compiled_graph.invoke(payload, config)
    interrupted = "__interrupt__" in result
    interrupt_value = result["__interrupt__"][0].value if interrupted else None
    return {
        "interrupted": interrupted,
        "interrupt_value": interrupt_value,
        "__interrupt__": result.get("__interrupt__"),
        "reply": result.get("reply", ""),
        "pending_enquiry": bool(result.get("pending_enquiry", False)),
        "draft_fields": result.get("draft_fields") or {},
        "event_id": result.get("event_id") or "",
        "approved": result.get("approved"),
        "saved": bool(result.get("saved", False)),
        "event": result.get("event"),
        "event_plan": result.get("event_plan", ""),
        "budget_summary": result.get("budget_summary", ""),
        "storage_backend": result.get("storage_backend"),
        "email_status": result.get("email_status"),
        "owner_email_status": result.get("owner_email_status"),
    }


def has_active_checkpoint(thread_id: str) -> bool:
    """Verify whether the checkpointer still holds a paused state for thread_id."""
    compiled_graph = _ensure_graph()
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = compiled_graph.get_state(config)
    return bool(snapshot and getattr(snapshot, "next", None))


def _format_approval_message(value: dict) -> str:
    event = value.get("event") if isinstance(value, dict) else {}
    if not isinstance(event, dict):
        return f"Event request awaiting approval:\n{value}"
    services = event.get("services") or []
    services_text = ", ".join(services) if isinstance(services, list) and services else "None specified"
    email_text = event.get("customer_email") or "Not provided"
    budget_val = event.get("budget_inr", event.get("budget", 0))
    iso_date = event.get("event_date", "")
    date_label = f"{iso_date} ({format_display_date(iso_date)})" if iso_date else ""
    plan_text = (event.get("event_plan") or "").strip()
    budget_note = (event.get("budget_summary") or "").strip()

    lines = [
        "OWNER / EVENT MANAGER REVIEW",
        f"Event ID : {event.get('event_id', 'Pending')}",
        f"Customer : {event.get('customer_name', '')}",
        f"Email    : {email_text}",
        f"Event    : {event.get('event_type', '')}",
        f"Date     : {date_label}",
        f"Location : {event.get('location', '')}",
        f"Guests   : {event.get('guest_count', '')}",
        f"Budget   : {format_inr(budget_val)}",
        f"Services : {services_text}",
    ]
    if plan_text:
        lines.append(f"\nPlan Summary:\n{plan_text}")
    if budget_note:
        lines.append(f"\nBudget Breakdown:\n{budget_note}")
    lines.append("\nApprove and save this event request?")
    return "\n".join(lines)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Welcome to Eventora! Send these six details, one per line:\n"
        "Name\n"
        "Event type\n"
        "Date\n"
        "Location\n"
        "Guest count\n"
        "Budget in INR"
    )


async def new_request(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    customer_sessions.pop(chat_id, None)
    await update.message.reply_text(
        "Started a fresh event request. Send these six details, one per line:\n"
        "Name\n"
        "Event type\n"
        "Date\n"
        "Location\n"
        "Guest count\n"
        "Budget in INR"
    )


async def myid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(f"Your Telegram chat ID is: {update.effective_chat.id}")


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message:
        return
    chat_id = update.effective_chat.id
    message = (update.message.text or "").strip()
    if not message:
        await update.message.reply_text("Please enter a message about your event.")
        return

    # Typed text containing "owner" or "owner:" must NEVER grant manager privileges.
    if message.lower().startswith("owner:"):
        message = message[6:].strip()
        if not message:
            await update.message.reply_text("Please provide your event details or question.")
            return

    # A complete 6-line submission starts a fresh request thread so old draft data is never reused.
    is_fresh_six_line = parse_six_line_input(message) is not None
    session = None if is_fresh_six_line else customer_sessions.get(chat_id)
    if session is None:
        session = {
            "thread_id": str(uuid.uuid4()),
            "draft_fields": {},
            "event_id": "",
        }

    thread_id = session["thread_id"]
    payload = {
        "message": message,
        "draft_fields": session.get("draft_fields") or {},
        "event_id": session.get("event_id") or "",
        "done": [],
    }

    try:
        result = await asyncio.to_thread(run_team, payload, thread_id)
    except Exception:
        log.exception("Eventora graph failed")
        await update.message.reply_text("Sorry, something went wrong while processing your request. Please try again.")
        return

    if result.get("pending_enquiry"):
        customer_sessions[chat_id] = {
            "thread_id": thread_id,
            "draft_fields": result.get("draft_fields") or {},
            "event_id": result.get("event_id") or session.get("event_id") or "",
        }
    elif result.get("interrupted"):
        # Clear completed intake draft so the next request starts fresh without leaking old fields.
        customer_sessions.pop(chat_id, None)
    elif not session.get("draft_fields"):
        customer_sessions.pop(chat_id, None)

    if result.get("interrupted"):
        owner_chat_id = get_owner_chat_id()
        if owner_chat_id == 0:
            log.error("OWNER_CHAT_ID is missing or invalid; cannot send approval request.")
            await update.message.reply_text(
                "Your request was prepared, but manager approval is not configured yet (OWNER_CHAT_ID missing)."
            )
            return

        value = result.get("interrupt_value") or {}
        event_id = (value.get("event") or {}).get("event_id", "") if isinstance(value, dict) else ""
        pending_store.put(thread_id, chat_id, event_id=event_id)
        buttons = InlineKeyboardMarkup([[
            InlineKeyboardButton("Approve", callback_data=f"yes|{thread_id}"),
            InlineKeyboardButton("Decline", callback_data=f"no|{thread_id}"),
        ]])
        try:
            await context.bot.send_message(
                owner_chat_id,
                _format_approval_message(value),
                reply_markup=buttons,
            )
        except Exception:
            pending_store.pop(thread_id)
            log.exception("Failed to deliver approval request to OWNER_CHAT_ID")
            await update.message.reply_text(
                "Your request was prepared, but I could not reach the manager on Telegram right now."
            )
            return

    await update.message.reply_text(result.get("reply") or "Your request has been received.")


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if not query:
        return

    owner_chat_id = get_owner_chat_id()
    if owner_chat_id == 0 or query.from_user.id != owner_chat_id:
        await query.answer("Only the configured Eventora manager can approve or decline.", show_alert=True)
        return

    raw_data = query.data or ""
    parts = raw_data.split("|", 1)
    if len(parts) != 2 or parts[0] not in {"yes", "no"} or not parts[1].strip():
        await query.answer("Invalid approval button payload.", show_alert=True)
        return

    answer, thread_id = parts[0], parts[1].strip()
    await query.answer()

    async with approval_lock:
        entry = pending_store.pop(thread_id)

    if entry is None:
        await query.edit_message_text(
            "This request is no longer pending. It may have already been processed or expired."
        )
        return

    customer_chat_id = entry["customer_chat_id"]

    if not has_active_checkpoint(thread_id):
        await query.edit_message_text(
            "This approval request expired because the bot restarted (in-memory checkpoint lost). "
            "Please ask the customer to submit the request again."
        )
        await context.bot.send_message(
            customer_chat_id,
            "Your pending event request expired after a bot restart. Please resend your event details.",
        )
        return

    try:
        from langgraph.types import Command

        result = await asyncio.to_thread(run_team, Command(resume=answer), thread_id)
        decision_label = "Approved" if answer == "yes" else "Declined"
        base_text = query.message.text if query.message else "Event request review"
        await query.edit_message_text(f"{base_text}\n\nDecision: {decision_label}")
        await context.bot.send_message(
            customer_chat_id,
            result.get("reply") or "Your event request was processed.",
        )
    except Exception:
        log.exception("Approval resume failed")
        base_text = query.message.text if query.message else "Event request review"
        await query.edit_message_text(f"{base_text}\n\nCould not process decision. Check team.log.")


def build_telegram_requests() -> tuple[HTTPXRequest, HTTPXRequest]:
    """Build separate HTTPXRequest clients for normal API calls and long-poll getUpdates."""
    api_request = HTTPXRequest(
        connection_pool_size=64,
        connect_timeout=TELEGRAM_CONNECT_TIMEOUT,
        read_timeout=TELEGRAM_READ_TIMEOUT,
        write_timeout=TELEGRAM_WRITE_TIMEOUT,
        pool_timeout=TELEGRAM_POOL_TIMEOUT,
    )
    updates_request = HTTPXRequest(
        connection_pool_size=16,
        connect_timeout=TELEGRAM_CONNECT_TIMEOUT,
        read_timeout=TELEGRAM_GET_UPDATES_READ_TIMEOUT,
        write_timeout=TELEGRAM_WRITE_TIMEOUT,
        pool_timeout=TELEGRAM_POOL_TIMEOUT,
    )
    return api_request, updates_request


def build_application(token: str) -> Application:
    """Create the Telegram Application with configured timeouts and handlers."""
    api_request, updates_request = build_telegram_requests()
    app = (
        Application.builder()
        .token(token)
        .request(api_request)
        .get_updates_request(updates_request)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("new", new_request))
    app.add_handler(CommandHandler("myid", myid))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    return app


async def verify_telegram_auth(
    token: str,
    max_attempts: int = TELEGRAM_STARTUP_MAX_RETRIES,
    retry_delay: float = TELEGRAM_RETRY_BASE_DELAY,
    bot_factory=None,
) -> tuple[bool, str]:
    """Verify Telegram bot authentication via getMe with limited retries on timeouts.

    Never logs or exposes the token. Returns (ok, status_message).
    """
    api_request, _ = build_telegram_requests()
    factory = bot_factory or (lambda: Bot(token=token, request=api_request))

    for attempt in range(1, max_attempts + 1):
        try:
            async with factory() as bot:
                me = await bot.get_me()
            username = f"@{me.username}" if getattr(me, "username", None) else f"id={me.id}"
            msg = f"Telegram authentication succeeded (connected as {username})."
            log.info(msg)
            return True, msg
        except InvalidToken:
            msg = (
                "Telegram authentication failed (InvalidToken). "
                "Verify TELEGRAM_BOT_TOKEN in Day-9/Eventora/.env."
            )
            log.error(msg)
            return False, msg
        except TimedOut:
            log.warning(
                "Telegram getMe timed out (attempt %d/%d).",
                attempt,
                max_attempts,
            )
            if attempt < max_attempts:
                await asyncio.sleep(retry_delay * attempt)
                continue
            msg = (
                f"Telegram authentication failed (TimedOut) after {max_attempts} attempt(s). "
                "Check network/proxy/firewall connectivity to api.telegram.org."
            )
            log.error(msg)
            return False, msg
        except NetworkError as exc:
            log.warning(
                "Telegram network error during getMe (attempt %d/%d): %s",
                attempt,
                max_attempts,
                type(exc).__name__,
            )
            if attempt < max_attempts:
                await asyncio.sleep(retry_delay * attempt)
                continue
            msg = (
                f"Telegram authentication failed ({type(exc).__name__}) after {max_attempts} attempt(s)."
            )
            log.error(msg)
            return False, msg

    return False, "Telegram authentication failed."


def main():
    try:
        warnings = validate_env(require_telegram=True)
    except RuntimeError as exc:
        log.error("Startup configuration error: %s", exc)
        print(f"Configuration error: {exc}")
        sys.exit(1)

    for warning in warnings:
        log.warning("Optional integration warning: %s", warning)

    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()

    auth_ok, auth_message = asyncio.run(verify_telegram_auth(token))
    print(auth_message)
    if not auth_ok:
        sys.exit(1)

    app = build_application(token)
    log.info(
        "Starting Eventora Day 9 Telegram polling (poll_timeout=%ss, get_updates_read_timeout=%ss)...",
        TELEGRAM_POLL_TIMEOUT,
        TELEGRAM_GET_UPDATES_READ_TIMEOUT,
    )
    try:
        app.run_polling(
            poll_interval=0.5,
            timeout=TELEGRAM_POLL_TIMEOUT,
            bootstrap_retries=TELEGRAM_BOOTSTRAP_RETRIES,
        )
    except InvalidToken:
        log.error("Telegram rejected TELEGRAM_BOT_TOKEN during polling (InvalidToken).")
        print("Configuration error: Telegram rejected TELEGRAM_BOT_TOKEN. Check Day-9/Eventora/.env.")
        sys.exit(1)
    except TimedOut:
        log.error("Telegram polling stopped due to repeated TimedOut errors.")
        print("Network error: Telegram polling timed out. Please retry when your connection is stable.")
        sys.exit(1)


if __name__ == "__main__":
    main()
