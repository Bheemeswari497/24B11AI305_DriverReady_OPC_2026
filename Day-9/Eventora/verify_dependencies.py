"""Safe dependency and environment verification script for Eventora Day 9."""
import importlib
import importlib.metadata
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

REQUIRED_IMPORTS = [
    ("dotenv", "python-dotenv"),
    ("telegram", "python-telegram-bot"),
    ("gspread", "gspread"),
    ("google.auth", "google-auth"),
    ("langgraph", "langgraph"),
    ("langchain", "langchain"),
    ("langchain_core", "langchain-core"),
    ("langchain_groq", "langchain-groq"),
    ("pydantic", "pydantic"),
    ("typing_extensions", "typing-extensions"),
    ("pytest", "pytest"),
]

ENV_VARS = [
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "TELEGRAM_BOT_TOKEN",
    "OWNER_CHAT_ID",
    "SHEET_ID",
    "GMAIL_ADDRESS",
    "GMAIL_APP_PASSWORD",
    "OWNER_EMAIL",
]


def check_dependencies() -> tuple[list[str], list[str]]:
    ok: list[str] = []
    missing: list[str] = []
    for module_name, package_name in REQUIRED_IMPORTS:
        try:
            importlib.import_module(module_name)
            try:
                version = importlib.metadata.version(package_name)
            except importlib.metadata.PackageNotFoundError:
                version = "installed"
            ok.append(f"{package_name} ({version})")
        except ImportError:
            missing.append(package_name)
    return ok, missing


def check_env_presence() -> dict[str, bool]:
    if ENV_FILE.exists():
        from dotenv import load_dotenv
        load_dotenv(ENV_FILE, override=False)
    return {var: bool((os.getenv(var) or "").strip()) for var in ENV_VARS}


def main() -> int:
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    print(f"Expected venv     : {BASE_DIR / '.venv' / 'Scripts' / 'python.exe'}")

    ok, missing = check_dependencies()
    print("\nInstalled dependencies:")
    for item in ok:
        print(f"  [OK] {item}")

    if missing:
        print("\nMissing dependencies:")
        for pkg in missing:
            print(f"  [MISSING] {pkg}")
        print("\nRun inside Day-9/Eventora:")
        print(r"  .\.venv\Scripts\python.exe -m pip install -r requirements.txt")
        return 1

    env_status = check_env_presence()
    print(f"\nEnvironment file ({ENV_FILE.name} exists: {ENV_FILE.exists()}):")
    for var, is_set in env_status.items():
        print(f"  {var}: {'SET' if is_set else 'NOT SET'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
