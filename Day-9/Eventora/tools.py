"""Day 9 environment configuration and LLM setup for Eventora."""
import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Always load .env strictly from the Day-9/Eventora directory, not Day-8.
BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE, override=False)

log = logging.getLogger("eventora")

PLACEHOLDER_VALUES = {"", "your_groq_api_key_here", "your_actual_key"}
REQUIRED_BOT_VARS = ("GROQ_API_KEY", "TELEGRAM_BOT_TOKEN", "OWNER_CHAT_ID")
OPTIONAL_INTEGRATION_VARS = ("GROQ_MODEL", "SHEET_ID", "GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL")


def validate_env(require_telegram: bool = False) -> list[str]:
    """Validate Day 9 environment variables without logging or exposing secret values.

    Returns a list of non-fatal warning messages for optional integrations.
    Raises RuntimeError if required credentials are missing or invalid.
    """
    missing_required: list[str] = []
    if (os.getenv("GROQ_API_KEY") or "").strip() in PLACEHOLDER_VALUES:
        missing_required.append("GROQ_API_KEY")

    if require_telegram:
        bot_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
        if not bot_token:
            missing_required.append("TELEGRAM_BOT_TOKEN")
        elif ":" not in bot_token or not bot_token.split(":", 1)[0].isdigit():
            missing_required.append("TELEGRAM_BOT_TOKEN (expected <bot_id>:<secret> format from @BotFather)")
        owner_raw = (os.getenv("OWNER_CHAT_ID") or "").strip()
        if not owner_raw:
            missing_required.append("OWNER_CHAT_ID")
        else:
            try:
                if int(owner_raw) == 0:
                    missing_required.append("OWNER_CHAT_ID (must be non-zero)")
            except ValueError:
                missing_required.append("OWNER_CHAT_ID (must be an integer chat ID)")

    if missing_required:
        raise RuntimeError(
            f"Missing or invalid required environment variable(s) in {ENV_FILE}: "
            + ", ".join(missing_required)
        )

    warnings: list[str] = []
    for var in OPTIONAL_INTEGRATION_VARS:
        if not (os.getenv(var) or "").strip():
            warnings.append(f"{var} is not set in {ENV_FILE}")
    return warnings


validate_env(require_telegram=False)

GROQ_MODEL = (os.getenv("GROQ_MODEL") or "").strip() or "openai/gpt-oss-20b"
_api_key = (os.getenv("GROQ_API_KEY") or "").strip()

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0.2,
    max_retries=3,
    api_key=_api_key,
)
