# Eventora — Day 8 Supervisor and Specialist Agents

This version builds on the supplied Day 7 Eventora project and adapts the Day 8 workshop's supervisor pattern.

## Agents and workflow

- **Supervisor:** routes an incoming message to the appropriate specialist.
- **Event Enquiry (Sales) Agent:** extracts a structured event request. It must not invent missing details.
- **Event Marketing Agent:** drafts social-media content; it does not publish.
- **Owner Approval:** pauses with LangGraph `interrupt()` before saving an event request.
- **Operations Agent:** saves the request to `data/event_requests.csv` only after YES approval.
- **Decline path:** a NO decision does not save the request.

A saved request is not a confirmed venue, vendor, payment, or booking.

## Windows / VS Code setup

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then add your own Groq key. Do not upload `.env` to GitHub.

```powershell
python app.py
```

## Test scenarios

1. Customer enquiry with all required details → review → answer YES → one CSV row is added.
2. Same type of enquiry → answer NO → no CSV row is added.
3. Incomplete enquiry → agent asks for missing details; no request is saved.
4. `Owner: write an Instagram post for our wedding planning service` → marketing draft is returned; nothing is published.
5. Inspect `team.log` to see supervisor routing and errors. Do not commit the log if it contains private customer information.

## Important limitations

- This is a learning MVP. It does not search real vendors, verify availability, calculate market prices, send invitations, accept payments, or make bookings.
- The terminal app starts a new thread for each message, so it does not retain a customer's multi-turn conversation.
- `InMemorySaver` is temporary and loses checkpoints when the process stops.
- The CSV writer appends rows; production needs a database and duplicate/idempotency protection.
- Validate dates and other business rules before using this with real customers.

## Day 7 functionality preserved

The structured event request, human approval pause, YES/NO branch, and CSV persistence remain. Day 8 adds supervisor routing, separate marketing and sales/enquiry agents, operations separation, and logging.
