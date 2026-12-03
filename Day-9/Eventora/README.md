# Eventora Day 9

Goal: connect your existing Day 8 LangGraph team to Telegram, Google Sheets and Gmail.

This is a starter scaffold, not a replacement for your Day 8 project. Copy your working `agents.py`, `team.py`, `graph.py`, event models and storage code into this folder. Preserve the working graph and adapt its imports and event fields.

## Windows setup
```powershell
cd Day-9\Eventora
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python verify_dependencies.py
```
Fill `.env` with your own credentials. Never upload `.env`, `credentials.json` or `team.log`.

## Implementation order
1. Verify the Day 8 graph still runs locally.
2. Implement Telegram `/start`, `/myid` and text handling in `bot.py`.
3. Add manager-only approval buttons and resume the same graph thread.
4. Connect `integrations/sheets_store.py`; keep CSV fallback.
5. Connect `integrations/email_service.py`.
6. Test approval, decline, unauthorized button clicks, Sheets failure and restart behavior.

## Run and test
```powershell
.\.venv\Scripts\python.exe verify_dependencies.py
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe bot.py
```

Suggested event columns: event_id, customer_name, event_type, event_date, location, guest_count, budget, services, estimated_quote, approval_status.
An estimate is not a confirmed vendor booking.
