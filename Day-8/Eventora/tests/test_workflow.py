import csv
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import groq
import httpx
from langgraph.types import Command

# Provide a test-only env var before importing Day-8 modules when .env is absent locally.
os.environ.setdefault("GROQ_API_KEY", "test_only_placeholder_not_used")

import agents as eventora_agents  # noqa: E402
import app as eventora_app  # noqa: E402
import team as eventora_team  # noqa: E402
import tools as eventora_tools  # noqa: E402


class FakeRunnable:
    """Simple deterministic replacement for LangChain runnables during unit tests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("FakeRunnable ran out of configured responses.")
        return self.responses.pop(0)


class Day8MultiAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "event_requests.csv"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _save_to_temp_csv(self, event):
        return eventora_tools.save_event_request(event, path=self.csv_path)

    def test_supervisor_routes_marketing_request_without_saving_csv(self):
        sup = FakeRunnable([
            eventora_agents.SupervisorDecision(next="marketing", reason="Marketing post requested"),
        ])
        mkt_llm = FakeRunnable([
            SimpleNamespace(content="Celebrate in style with Eventora! Custom event planning tailored for you."),
        ])
        config = {"configurable": {"thread_id": "d8-mkt-1"}, "recursion_limit": 15}

        with (
            patch.object(eventora_team, "supervisor_model", sup),
            patch.object(eventora_agents, "llm", mkt_llm),
            patch.object(eventora_agents, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            result = eventora_team.graph.invoke(
                {"message": "Write an Instagram post for our wedding planning service", "done": []},
                config,
            )

        self.assertNotIn("__interrupt__", result)
        self.assertIn("marketing", result["done"])
        self.assertIn("Celebrate in style with Eventora!", result["reply"])
        self.assertFalse(self.csv_path.exists())

    def test_supervisor_routes_customer_question_to_sales_qa(self):
        sup = FakeRunnable([
            eventora_agents.SupervisorDecision(next="sales", reason="Customer question"),
        ])
        ext = FakeRunnable([
            eventora_agents.ExtractedEventCheck(request_kind="question"),
        ])
        qa_llm = FakeRunnable([
            SimpleNamespace(content="Eventora helps plan weddings, birthdays, engagements, and corporate events."),
        ])
        config = {"configurable": {"thread_id": "d8-qa-1"}, "recursion_limit": 15}

        with (
            patch.object(eventora_team, "supervisor_model", sup),
            patch.object(eventora_agents, "extractor", ext),
            patch.object(eventora_agents, "llm", qa_llm),
            patch.object(eventora_agents, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            result = eventora_team.graph.invoke(
                {"message": "What services does Eventora provide?", "done": []},
                config,
            )

        self.assertNotIn("__interrupt__", result)
        self.assertFalse(result["pending_enquiry"])
        self.assertIn("weddings, birthdays", result["reply"].lower())
        self.assertFalse(self.csv_path.exists())

    def test_complete_enquiry_yes_approval_saves_once(self):
        sup = FakeRunnable([
            eventora_agents.SupervisorDecision(next="sales", reason="Customer event enquiry"),
        ])
        ext = FakeRunnable([
            eventora_agents.ExtractedEventCheck(
                request_kind="event_request",
                customer_name="Ananya",
                event_type="wedding",
                event_date="20 January 2027",
                location="Vijayawada",
                guest_count=300,
                budget=1200000,
                services=["venue", "catering", "decoration", "photography"],
            ),
        ])
        config = {"configurable": {"thread_id": "d8-yes-1"}, "recursion_limit": 15}

        with (
            patch.object(eventora_team, "supervisor_model", sup),
            patch.object(eventora_agents, "extractor", ext),
            patch.object(eventora_agents, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            paused = eventora_team.graph.invoke(
                {"message": "I am Ananya planning a wedding on 20 January 2027 in Vijayawada for 300 guests budget 1200000 venue catering decoration photography", "done": []},
                config,
            )
            self.assertIn("__interrupt__", paused)
            self.assertEqual(paused["__interrupt__"][0].value["event"]["customer_name"], "Ananya")

            resumed = eventora_team.graph.invoke(Command(resume="yes"), config)

        self.assertTrue(resumed["approved"])
        self.assertTrue(resumed["saved"])
        self.assertIn("not a confirmed vendor booking", resumed["reply"].lower())

        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["customer_name"], "Ananya")

    def test_complete_enquiry_no_approval_does_not_save(self):
        sup = FakeRunnable([
            eventora_agents.SupervisorDecision(next="sales", reason="Customer event enquiry"),
        ])
        ext = FakeRunnable([
            eventora_agents.ExtractedEventCheck(
                request_kind="event_request",
                customer_name="Kiran",
                event_type="corporate event",
                event_date="15 February 2027",
                location="Hyderabad",
                guest_count=120,
                budget=500000,
                services=["venue", "catering"],
            ),
        ])
        config = {"configurable": {"thread_id": "d8-no-1"}, "recursion_limit": 15}

        with (
            patch.object(eventora_team, "supervisor_model", sup),
            patch.object(eventora_agents, "extractor", ext),
            patch.object(eventora_agents, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            paused = eventora_team.graph.invoke(
                {"message": "Kiran corporate event in Hyderabad on 15 Feb 2027 for 120 guests budget 500000 venue catering", "done": []},
                config,
            )
            self.assertIn("__interrupt__", paused)
            resumed = eventora_team.graph.invoke(Command(resume="no"), config)

        self.assertFalse(resumed["approved"])
        self.assertFalse(resumed["saved"])
        self.assertIn("did not save", resumed["reply"].lower())
        self.assertFalse(self.csv_path.exists())

    def test_incomplete_or_invalid_enquiry_stops_with_clear_feedback(self):
        sup = FakeRunnable([
            eventora_agents.SupervisorDecision(next="sales", reason="Customer event enquiry"),
        ])
        ext = FakeRunnable([
            eventora_agents.ExtractedEventCheck(
                request_kind="event_request",
                customer_name="Rohan",
                event_type="birthday",
                event_date=None,
                location="Guntur",
                guest_count=0,
                budget=-500,
                services=[],
            ),
        ])
        config = {"configurable": {"thread_id": "d8-invalid-1"}, "recursion_limit": 15}

        with (
            patch.object(eventora_team, "supervisor_model", sup),
            patch.object(eventora_agents, "extractor", ext),
            patch.object(eventora_agents, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            result = eventora_team.graph.invoke(
                {"message": "Rohan birthday in Guntur for 0 guests budget -500", "done": []},
                config,
            )

        self.assertNotIn("__interrupt__", result)
        self.assertTrue(result["pending_enquiry"])
        self.assertIn("event date", result["reply"].lower())
        self.assertIn("guest count (0) must be at least 1", result["reply"].lower())
        self.assertIn("budget (-500.0) must be greater than 0", result["reply"].lower())
        self.assertFalse(self.csv_path.exists())

    def test_cli_chatbot_multi_turn_loop_and_banner(self):
        sup = FakeRunnable([
            eventora_agents.SupervisorDecision(next="sales", reason="Question"),
            eventora_agents.SupervisorDecision(next="marketing", reason="Marketing"),
            eventora_agents.SupervisorDecision(next="sales", reason="Enquiry"),
        ])
        ext = FakeRunnable([
            eventora_agents.ExtractedEventCheck(request_kind="question"),
            eventora_agents.ExtractedEventCheck(
                request_kind="event_request",
                customer_name="Meera",
                event_type="engagement",
                event_date="10 April 2027",
                location="Tirupati",
                guest_count=150,
                budget=400000,
                services=["venue", "decoration"],
            ),
        ])
        text_llm = FakeRunnable([
            SimpleNamespace(content="We help plan weddings, birthdays, engagements, and corporate events."),
            SimpleNamespace(content="Make your celebration unforgettable with Eventora!"),
        ])

        inputs = iter([
            "What events do you plan?",
            "Write a short promo caption for Eventora",
            "Meera engagement on 10 April 2027 in Tirupati for 150 guests budget 400000 venue decoration",
            "yes",
            "exit",
        ])
        output = io.StringIO()

        with (
            patch.object(eventora_team, "supervisor_model", sup),
            patch.object(eventora_agents, "extractor", ext),
            patch.object(eventora_agents, "llm", text_llm),
            patch.object(eventora_agents, "save_event_request", side_effect=self._save_to_temp_csv),
            patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
            redirect_stdout(output),
        ):
            eventora_app.main()

        printed = output.getvalue()
        self.assertIn("Welcome to Eventora AI - Your Smart Event Planning Assistant!", printed)
        self.assertIn("Eventora AI: We help plan weddings", printed)
        self.assertIn("Eventora AI: Make your celebration unforgettable with Eventora!", printed)
        self.assertIn("OWNER / EVENT MANAGER REVIEW", printed)
        self.assertIn("Eventora AI: Thank you for using Eventora AI!", printed)

        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["customer_name"], "Meera")

    def test_groq_llm_uses_configured_model_and_handles_connection_errors(self):
        self.assertEqual(eventora_tools.llm.model_name, eventora_tools.GROQ_MODEL)

        dummy_request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        conn_error = groq.APIConnectionError(request=dummy_request)
        inputs = iter(["Hi", "exit"])
        output = io.StringIO()

        with (
            patch.object(eventora_app.graph, "invoke", side_effect=conn_error),
            patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
            redirect_stdout(output),
        ):
            eventora_app.main()

        printed = output.getvalue()
        self.assertIn("Could not connect to Groq right now", printed)
        self.assertIn("Eventora AI: Thank you for using Eventora AI!", printed)


if __name__ == "__main__":
    unittest.main()
