# Eventora — AI Event Management Assistant

Eventora is a Day 7 multi-agent workshop adaptation for an event-management business. It follows the lesson's VS Code project structure and approval workflow.

## What this version does

1. A customer describes an event in natural language.
2. The Planning & Sales step uses Groq structured output to prepare and validate an event request (checking for missing details, guest count >= 1, and budget > 0).
3. LangGraph pauses at `interrupt()` and shows the request to the owner/event manager.
4. If the owner answers **yes**, the Operations step records the request in `data/event_requests.csv` (skipping duplicate entries).
5. If the owner answers **no**, the decline step responds politely and does not save the request.

**Important:** approval records an event request only. It does not confirm a venue, vendor, reservation, or payment.

## Project structure

```text
Eventora/
├── app.py
├── graph.py
├── tools.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   ├── .gitkeep
│   └── (event_requests.csv is created after approval)
└── tests/
    ├── test.csv
    └── test_workflow.py
```

## Setup on Windows (VS Code)

Open the Eventora folder in VS Code, then open Terminal:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own Groq API key:

```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=openai/gpt-oss-20b
```

Do not share `.env` or upload it to GitHub. If a real API key was included in a ZIP or shared publicly, revoke it and create a new key.

## Run

```powershell
python app.py
```

Example customer message (replace the details with your own):

```text
I am Ananya. I am planning a wedding on 20 January 2027 in Vijayawada
for 300 guests. My total budget is 1200000 rupees. I need venue,
catering, decoration and photography.
```

The terminal displays the extracted request and asks the owner/event manager for `yes` or `no`.

## Test both paths

- **Automated workflow tests (uses a mocked LLM extractor, no API call required):**

```powershell
python -m unittest discover -s tests -v
```

- **YES path:** approve a request and confirm that one row is added to `data/event_requests.csv`.
- **NO path:** reject a different request and confirm that no new row is added.
- **Validation test:** try a message with missing details, `0` guests, or non-positive budget. Planning & Sales stops before approval and reports what is missing or invalid.

## Day 7 concepts covered

- Colab-to-VS-Code project layout
- `.venv`, `requirements.txt`, `.env`, `.gitignore`
- Splitting work by role and permissions
- Pydantic structured hand-off
- LangGraph shared state
- Checkpointer and `thread_id`
- Human-in-the-loop approval using `interrupt()` and `Command(resume=...)`
- Separate Operations and Decline paths

## Current limitations

- This is a workshop MVP, not a production event marketplace.
- `InMemorySaver` keeps checkpoints in memory only; a process restart loses paused runs.
- The request is saved locally as CSV, not in a database.
- Vendor discovery, live availability, quotations, payments, customer login, and notifications are not implemented yet.
- The model extracts the details supplied by the customer; it must not invent vendor availability or prices.

## Before production

Add authentication and role-based access, database-backed storage and checkpoints, input validation, audit logs, vendor verification, booking/payment integrations, and privacy/security controls.
