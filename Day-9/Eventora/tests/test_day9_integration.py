"""Comprehensive integration & unit tests for Eventora Day 9."""
import asyncio
import csv
import os
import smtplib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langgraph.types import Command
from telegram.error import InvalidToken, TimedOut

DAY9_DIR = Path(__file__).resolve().parent.parent
if str(DAY9_DIR) not in sys.path:
    sys.path.insert(0, str(DAY9_DIR))

os.environ.setdefault("GROQ_API_KEY", "test_only_key_not_real")
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
os.environ.setdefault("OWNER_CHAT_ID", "999000111")

import agents as d9_agents  # noqa: E402
import bot as d9_bot  # noqa: E402
import team as d9_team  # noqa: E402
import tools as d9_tools  # noqa: E402
from integrations import email_service, sheets_store  # noqa: E402


class FakeRunnable:
    def __init__(self, responses):
        self.responses = list(responses)

    def invoke(self, _messages):
        if not self.responses:
            raise AssertionError("FakeRunnable ran out of responses.")
        return self.responses.pop(0)


def _make_message_update(chat_id: int, text: str):
    msg = SimpleNamespace(text=text, reply_text=AsyncMock())
    return SimpleNamespace(
        message=msg,
        effective_chat=SimpleNamespace(id=chat_id),
    )


def _make_callback_update(from_user_id: int, data: str, message_text: str = "Review"):
    query = SimpleNamespace(
        from_user=SimpleNamespace(id=from_user_id),
        data=data,
        message=SimpleNamespace(text=message_text),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    return SimpleNamespace(callback_query=query)


def _make_context():
    return SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock()))


@pytest.fixture(autouse=True)
def isolated_bot_state(tmp_path, monkeypatch):
    d9_bot.customer_sessions.clear()
    monkeypatch.setattr(d9_bot, "pending_store", d9_bot.PendingApprovalStore(tmp_path / "pending.json"))
    monkeypatch.setenv("OWNER_CHAT_ID", "999000111")
    yield
    d9_bot.customer_sessions.clear()


# 1. /start and /new UX
def test_telegram_start_and_new_command():
    ctx = _make_context()
    u_start = _make_message_update(101, "/start")
    asyncio.run(d9_bot.start(u_start, ctx))
    reply = u_start.message.reply_text.call_args.args[0]
    assert "Welcome to Eventora! Send these six details, one per line:" in reply
    assert "Budget in INR" in reply

    d9_bot.customer_sessions[101] = {"thread_id": "old-thread", "draft_fields": {"customer_name": "Old"}, "event_id": "EVT-OLD"}
    u_new = _make_message_update(101, "/new")
    asyncio.run(d9_bot.new_request(u_new, ctx))
    assert 101 not in d9_bot.customer_sessions
    assert "fresh event request" in u_new.message.reply_text.call_args.args[0].lower()


# 2. /myid
def test_telegram_myid():
    update = _make_message_update(5551234, "/myid")
    asyncio.run(d9_bot.myid(update, _make_context()))
    update.message.reply_text.assert_awaited_once_with("Your Telegram chat ID is: 5551234")


# 3. Exact 6-line Bheem parsing, ISO date, INR budget (not lakhs!), optional services/email
def test_exact_bheem_six_line_parsing_and_expected_workflow(tmp_path, monkeypatch):
    csv_file = tmp_path / "events.csv"
    monkeypatch.setenv("GMAIL_ADDRESS", "sender@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "app_pass_not_real")
    monkeypatch.setenv("OWNER_EMAIL", "owner@example.com")

    bheem_text = "Bheem\nBirthday\n27-12-2026\nBhatlapalika\n500\n100000"
    parsed = d9_agents.parse_six_line_input(bheem_text)
    validated, err = d9_agents.validate_draft_dict(parsed)
    assert err == ""
    assert validated.model_dump() == {
        "customer_name": "Bheem",
        "event_type": "Birthday",
        "event_date": "2026-12-27",
        "location": "Bhatlapalika",
        "guest_count": 500,
        "budget_inr": 100000,
        "services": [],
        "customer_email": None,
    }

    plan_and_budget_llm = FakeRunnable([
        SimpleNamespace(content="- Venue & seating for 500 guests\n- Birthday stage & sound\n- Catering schedule"),
        SimpleNamespace(content="- Venue & decor: ₹40,000\n- Catering: ₹45,000\n- Contingency: ₹15,000"),
    ])
    ctx = _make_context()
    with (
        patch.object(d9_agents, "llm", plan_and_budget_llm),
        patch.object(d9_agents, "save_event", side_effect=lambda r: sheets_store.save_event(r, csv_path=csv_file)),
        patch.object(email_service, "send_quotation") as mock_mail,
    ):
        u = _make_message_update(401, bheem_text)
        asyncio.run(d9_bot.on_message(u, ctx))

        customer_reply = u.message.reply_text.call_args.args[0]
        assert "Thanks, Bheem! Your Birthday request for 27 December 2026 in Bhatlapalika has been received." in customer_reply
        assert "Guests: 500" in customer_reply
        assert "Budget: ₹1,00,000" in customer_reply
        assert "I am preparing your event plan and sending it for manager review." in customer_reply

        manager_msg = ctx.bot.send_message.call_args.args[1]
        assert "Bheem" in manager_msg
        assert "2026-12-27" in manager_msg
        assert "Bhatlapalika" in manager_msg
        assert "₹1,00,000" in manager_msg

        approve_cb = ctx.bot.send_message.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
        cb_update = _make_callback_update(999000111, approve_cb, manager_msg)
        asyncio.run(d9_bot.on_button(cb_update, ctx))

        # Duplicate callback click must not save or email twice
        dup_cb = _make_callback_update(999000111, approve_cb, manager_msg)
        asyncio.run(d9_bot.on_button(dup_cb, ctx))

    assert "no longer pending" in dup_cb.callback_query.edit_message_text.call_args.args[0].lower()
    # Only OWNER_EMAIL notified because customer_email is None
    mock_mail.assert_called_once()
    assert mock_mail.call_args.kwargs["to_email"] == "owner@example.com"
    assert "Bheem" in mock_mail.call_args.kwargs["body"]
    assert "2026-12-27" in mock_mail.call_args.kwargs["body"]

    rows = list(csv.DictReader(csv_file.open("r", encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["customer_name"] == "Bheem"
    assert rows[0]["event_date"] == "2026-12-27"
    assert rows[0]["guest_count"] == "500"
    assert rows[0]["budget"] == "100000.00"
    assert rows[0]["approval_status"] == "APPROVED"


# 4. Different dates, budgets, guest counts, labelled input, and invalid inputs
def test_dates_budgets_guests_and_labelled_parsing():
    assert d9_agents.parse_event_date("27-12-2026") == "2026-12-27"
    assert d9_agents.parse_event_date("2027-01-20") == "2027-01-20"
    assert d9_agents.parse_event_date("31-02-2026") is None

    assert d9_agents.parse_inr_amount("100000") == 100000
    assert d9_agents.parse_inr_amount("₹1,00,000") == 100000
    assert d9_agents.parse_inr_amount("8 lakhs") == 800000

    labelled = d9_agents.parse_labelled_input(
        "Name: Bindu\nEvent type: Engagement\nDate: 2027-02-14\nLocation: Vijayawada\nGuests: 250\nBudget: 350000\nEmail: bindu@example.com"
    )
    validated, err = d9_agents.validate_draft_dict(labelled)
    assert err == ""
    assert validated.customer_name == "Bindu"
    assert validated.event_date == "2027-02-14"
    assert validated.budget_inr == 350000
    assert validated.services == []
    assert validated.customer_email == "bindu@example.com"

    bad_validated, bad_err = d9_agents.validate_draft_dict({
        "customer_name": "Test",
        "event_type": "Wedding",
        "event_date": "31-02-2026",
        "location": "Guntur",
        "guest_count": 0,
        "budget_inr": -500,
    })
    assert bad_validated is None
    assert "date" in bad_err.lower()
    assert "guest count" in bad_err.lower()
    assert "budget" in bad_err.lower()


# 5. Multiple customers isolated & no leaking of Meera -> Bheem/Bindu
def test_multiple_customers_and_multiple_events_from_one_customer(tmp_path, monkeypatch):
    csv_file = tmp_path / "events.csv"
    monkeypatch.setenv("OWNER_EMAIL", "")

    plan_llm = FakeRunnable([
        SimpleNamespace(content="Plan Bheem 1"), SimpleNamespace(content="Budget Bheem 1"),
        SimpleNamespace(content="Plan Bindu"), SimpleNamespace(content="Budget Bindu"),
        SimpleNamespace(content="Plan Meera"), SimpleNamespace(content="Budget Meera"),
        SimpleNamespace(content="Plan Bheem 2"), SimpleNamespace(content="Budget Bheem 2"),
    ])
    ctx = _make_context()

    with (
        patch.object(d9_agents, "llm", plan_llm),
        patch.object(d9_agents, "save_event", side_effect=lambda r: sheets_store.save_event(r, csv_path=csv_file)),
    ):
        # Meera partial enquiry (missing budget)
        u_meera_1 = _make_message_update(1001, "Name: Meera\nEvent: Reception\nDate: 10-03-2027\nLocation: Tirupati\nGuests: 150")
        asyncio.run(d9_bot.on_message(u_meera_1, ctx))
        assert 1001 in d9_bot.customer_sessions
        assert "budget" in u_meera_1.message.reply_text.call_args.args[0].lower()

        # Meanwhile Bheem sends complete 6-line request -> must NOT contain Meera's data
        u_bheem_1 = _make_message_update(1002, "Bheem\nBirthday\n27-12-2026\nBhatlapalika\n500\n100000")
        asyncio.run(d9_bot.on_message(u_bheem_1, ctx))
        assert "Bheem" in u_bheem_1.message.reply_text.call_args.args[0]
        assert "Meera" not in ctx.bot.send_message.call_args.args[1]

        # Bindu sends complete 6-line request -> must NOT contain Meera's or Bheem's data
        u_bindu = _make_message_update(1003, "Bindu\nWedding\n15-04-2027\nHyderabad\n400\n900000")
        asyncio.run(d9_bot.on_message(u_bindu, ctx))
        assert "Bindu" in u_bindu.message.reply_text.call_args.args[0]

        # Meera sends only the missing budget -> preserves Meera's valid existing fields
        u_meera_2 = _make_message_update(1001, "Budget: 450000")
        asyncio.run(d9_bot.on_message(u_meera_2, ctx))
        assert "Meera" in u_meera_2.message.reply_text.call_args.args[0]
        assert "Tirupati" in u_meera_2.message.reply_text.call_args.args[0]

        # Bheem sends a SECOND event (even with same details!) -> gets new event_id and is NOT treated as duplicate
        u_bheem_2 = _make_message_update(1002, "Bheem\nBirthday\n27-12-2026\nBhatlapalika\n500\n100000")
        asyncio.run(d9_bot.on_message(u_bheem_2, ctx))

        # Approve both Bheem requests
        bheem_cb_1 = ctx.bot.send_message.call_args_list[0].kwargs["reply_markup"].inline_keyboard[0][0].callback_data
        bheem_cb_2 = ctx.bot.send_message.call_args_list[3].kwargs["reply_markup"].inline_keyboard[0][0].callback_data
        asyncio.run(d9_bot.on_button(_make_callback_update(999000111, bheem_cb_1), ctx))
        asyncio.run(d9_bot.on_button(_make_callback_update(999000111, bheem_cb_2), ctx))

    rows = list(csv.DictReader(csv_file.open("r", encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["event_id"] != rows[1]["event_id"]


# 6. Customer question + natural language + manager decline + unauthorized protection
def test_question_decline_and_security(tmp_path):
    csv_file = tmp_path / "events.csv"
    ctx = _make_context()

    sup = FakeRunnable([d9_agents.SupervisorDecision(next="sales", reason="Greeting")])
    ext = FakeRunnable([d9_agents.ExtractedEventCheck(request_kind="question")])
    qa_llm = FakeRunnable([SimpleNamespace(content="Hello! Send your 6 event lines anytime.")])

    with (
        patch.object(d9_team, "supervisor_model", sup),
        patch.object(d9_agents, "extractor", ext),
        patch.object(d9_agents, "llm", qa_llm),
    ):
        u_hi = _make_message_update(2001, "hi")
        asyncio.run(d9_bot.on_message(u_hi, ctx))
        assert "6 event lines" in u_hi.message.reply_text.call_args.args[0]

    # Decline path must never save or email
    plan_llm = FakeRunnable([SimpleNamespace(content="Plan"), SimpleNamespace(content="Budget")])
    with (
        patch.object(d9_agents, "llm", plan_llm),
        patch.object(d9_agents, "save_event", side_effect=lambda r: sheets_store.save_event(r, csv_path=csv_file)),
        patch.object(email_service, "send_quotation") as mock_mail,
    ):
        u_req = _make_message_update(2002, "Kiran\nCorporate\n15-02-2027\nHyderabad\n120\n500000")
        asyncio.run(d9_bot.on_message(u_req, ctx))
        decline_cb = ctx.bot.send_message.call_args.kwargs["reply_markup"].inline_keyboard[0][1].callback_data

        # Unauthorized user cannot click Decline/Approve
        unauth = _make_callback_update(2002, decline_cb)
        asyncio.run(d9_bot.on_button(unauth, ctx))
        unauth.callback_query.answer.assert_awaited_once_with(
            "Only the configured Eventora manager can approve or decline.", show_alert=True
        )

        # Authorized manager declines
        auth_decline = _make_callback_update(999000111, decline_cb)
        asyncio.run(d9_bot.on_button(auth_decline, ctx))

    assert not csv_file.exists()
    mock_mail.assert_not_called()
    assert "did not save" in ctx.bot.send_message.call_args_list[-1].args[1].lower()


# 7. Google Sheets validation, failure fallback, valid write, and Gmail checks
def test_sheets_and_gmail_integrations(tmp_path, monkeypatch, caplog):
    csv_file = tmp_path / "events.csv"
    oauth_creds = tmp_path / "oauth.json"
    oauth_creds.write_text('{"installed":{"client_secret":"SECRET_XYZ"}}', encoding="utf-8")
    ok, msg = sheets_store.validate_service_account_json(oauth_creds)
    assert ok is False
    assert "OAuth 2.0" in msg
    assert "SECRET_XYZ" not in msg

    valid_sa = tmp_path / "sa.json"
    valid_sa.write_text(
        '{"type":"service_account","project_id":"p1","private_key_id":"k1",'
        '"private_key":"PRIVATE","client_email":"sa@p1.iam.gserviceaccount.com","client_id":"1",'
        '"token_uri":"https://oauth2.googleapis.com/token"}',
        encoding="utf-8",
    )
    assert sheets_store.validate_service_account_json(valid_sa)[0] is True

    monkeypatch.setenv("SHEET_ID", "sheet_1")
    monkeypatch.setattr(sheets_store, "CREDENTIALS_PATH", valid_sa)

    rows_in_sheet = []
    fake_sheet = MagicMock()
    fake_sheet.get_all_values.side_effect = lambda: list(rows_in_sheet)
    fake_sheet.append_row.side_effect = lambda r: rows_in_sheet.append(r)
    fake_gspread = MagicMock()
    fake_gspread.authorize.return_value.open_by_key.return_value.sheet1 = fake_sheet

    rec = {
        "event_id": "EVT-GS99",
        "customer_name": "Bheem",
        "event_type": "Birthday",
        "event_date": "2026-12-27",
        "location": "Bhatlapalika",
        "guest_count": 500,
        "budget_inr": 100000,
        "services": "",
        "estimated_quote": "₹1,00,000",
        "approval_status": "APPROVED",
    }
    with (
        patch.dict(sys.modules, {"gspread": fake_gspread}),
        patch("google.oauth2.service_account.Credentials.from_service_account_file", return_value=MagicMock()),
    ):
        assert sheets_store.save_event(rec, csv_path=csv_file) == {"saved": True, "backend": "google_sheets"}
        assert sheets_store.save_event(rec, csv_path=csv_file) == {"saved": False, "backend": "duplicate_skipped"}

    # Sheets API failure -> falls back to CSV
    fake_gspread.authorize.side_effect = RuntimeError("Network down")
    rec_fallback = dict(rec, event_id="EVT-FB1")
    with (
        patch.dict(sys.modules, {"gspread": fake_gspread}),
        patch("google.oauth2.service_account.Credentials.from_service_account_file", return_value=MagicMock()),
    ):
        fb = sheets_store.save_event(rec_fallback, csv_path=csv_file)
    assert fb["saved"] is True
    assert fb["backend"] == "csv_fallback"

    # Gmail: valid customer + owner, missing customer + owner, auth error secret safety
    monkeypatch.setenv("GMAIL_ADDRESS", "sender@example.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "SECRET_GMAIL_PW")
    monkeypatch.setenv("OWNER_EMAIL", "owner@example.com")

    with patch.object(email_service, "send_quotation") as mock_send:
        res_both = email_service.send_event_confirmation(dict(rec, customer_email="bheem@example.com"))
    assert res_both["sent"] is True
    assert res_both["owner_sent"] is True
    assert mock_send.call_count == 2

    with patch.object(email_service, "send_quotation") as mock_send:
        res_owner_only = email_service.send_event_confirmation(dict(rec, customer_email=""))
    assert res_owner_only["sent"] is False
    assert res_owner_only["status"] == "skipped_missing_email"
    assert res_owner_only["owner_sent"] is True

    caplog.clear()
    with patch("smtplib.SMTP_SSL", side_effect=smtplib.SMTPAuthenticationError(535, b"Auth fail")):
        res_auth = email_service.send_event_confirmation(dict(rec, customer_email="bheem@example.com"))
    assert res_auth["status"] == "smtp_auth_error"
    assert "SECRET_GMAIL_PW" not in caplog.text


# 8. Telegram timeouts, auth check, and env validation
def test_telegram_auth_and_env_validation(monkeypatch, caplog):
    class FakeBot:
        def __init__(self, exc):
            self.exc = exc

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get_me(self):
            raise self.exc

    ok_t, msg_t = asyncio.run(
        d9_bot.verify_telegram_auth(
            "123:SECRET_TOKEN",
            max_attempts=2,
            retry_delay=0.0,
            bot_factory=lambda: FakeBot(TimedOut()),
        )
    )
    assert ok_t is False
    assert "TimedOut" in msg_t

    caplog.clear()
    ok_i, msg_i = asyncio.run(
        d9_bot.verify_telegram_auth(
            "123:SECRET_TOKEN",
            max_attempts=2,
            retry_delay=0.0,
            bot_factory=lambda: FakeBot(InvalidToken("123:SECRET_TOKEN")),
        )
    )
    assert ok_i is False
    assert "InvalidToken" in msg_i
    assert "SECRET_TOKEN" not in caplog.text

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        d9_tools.validate_env(require_telegram=True)


# 9. Natural language extraction, optional services/email follow-up, and /new after completed request
def test_natural_language_and_optional_services_followup(tmp_path, monkeypatch):
    csv_file = tmp_path / "events.csv"
    monkeypatch.setenv("OWNER_EMAIL", "")
    ctx = _make_context()

    sup = FakeRunnable([
        d9_agents.SupervisorDecision(next="sales", reason="Natural language partial"),
        d9_agents.SupervisorDecision(next="sales", reason="Followup services & email"),
        d9_agents.SupervisorDecision(next="sales", reason="Natural language complete"),
    ])
    ext = FakeRunnable([
        d9_agents.ExtractedEventCheck(
            request_kind="event_request",
            customer_name="Lakshmi",
            event_type="Engagement",
            event_date="18-09-2027",
            location="Kakinada",
            guest_count=120,
            budget_inr=None,
        ),
        d9_agents.ExtractedEventCheck(
            request_kind="event_request",
            customer_name="Arjun",
            event_type="Wedding",
            event_date="2027-11-25",
            location="Vijayawada",
            guest_count=600,
            budget_inr=1500000,
            services=[],
        ),
    ])
    plan_llm = FakeRunnable([
        SimpleNamespace(content="Plan Lakshmi"), SimpleNamespace(content="Budget Lakshmi"),
        SimpleNamespace(content="Plan Arjun"), SimpleNamespace(content="Budget Arjun"),
    ])

    with (
        patch.object(d9_team, "supervisor_model", sup),
        patch.object(d9_agents, "extractor", ext),
        patch.object(d9_agents, "llm", plan_llm),
        patch.object(d9_agents, "save_event", side_effect=lambda r: sheets_store.save_event(r, csv_path=csv_file)),
    ):
        u1 = _make_message_update(3001, "Hi I am Lakshmi planning an engagement on 18-09-2027 in Kakinada for 120 guests")
        asyncio.run(d9_bot.on_message(u1, ctx))
        assert 3001 in d9_bot.customer_sessions

        # Provide budget + optional services & email in one labelled follow-up
        u2 = _make_message_update(3001, "Budget: 300000\nServices: catering, photography\nEmail: lakshmi@example.com")
        asyncio.run(d9_bot.on_message(u2, ctx))
        assert 3001 not in d9_bot.customer_sessions
        mgr_msg = ctx.bot.send_message.call_args.args[1]
        assert "Lakshmi" in mgr_msg
        assert "catering, photography" in mgr_msg
        assert "lakshmi@example.com" in mgr_msg

        # New request after completed request (via natural language) starts clean
        u3 = _make_message_update(3001, "I am Arjun planning a wedding on 2027-11-25 in Vijayawada for 600 guests budget 1500000")
        asyncio.run(d9_bot.on_message(u3, ctx))
        mgr_msg_2 = ctx.bot.send_message.call_args.args[1]
        assert "Arjun" in mgr_msg_2
        assert "Lakshmi" not in mgr_msg_2

