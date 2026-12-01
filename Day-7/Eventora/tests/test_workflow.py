import csv
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langgraph.types import Command

# Provide a test-only env var before importing graph/tools if .env is absent locally.
os.environ.setdefault("GROQ_API_KEY", "test_only_placeholder_not_used")

import app as eventora_app  # noqa: E402
import graph as eventora_graph  # noqa: E402
import tools as eventora_tools  # noqa: E402


class FakeExtractor:
    """Deterministic stand-in for the Groq structured extractor during local tests."""

    def __init__(self, responses):
        self.responses = list(responses)

    def invoke(self, _messages):
        if not self.responses:
            raise AssertionError("FakeExtractor ran out of configured responses.")
        return self.responses.pop(0)


class EventoraWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "event_requests.csv"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _save_to_temp_csv(self, event):
        return eventora_tools.save_event_request(event, path=self.csv_path)

    def test_yes_approval_path_saves_one_row_and_does_not_confirm_booking(self):
        draft = eventora_graph.ExtractedEventDraft(
            customer_name="Ananya",
            event_type="wedding",
            event_date="20 January 2027",
            location="Vijayawada",
            guest_count=300,
            budget=1200000,
            services=["venue", "catering", "decoration", "photography"],
        )
        config = {"configurable": {"thread_id": "yes-thread-1"}}

        with (
            patch.object(eventora_graph, "extractor", FakeExtractor([draft])),
            patch.object(eventora_graph, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            paused = eventora_graph.graph.invoke(
                {"message": "Wedding for Ananya in Vijayawada"},
                config,
            )
            self.assertIn("__interrupt__", paused)
            interrupt_payload = paused["__interrupt__"][0].value
            self.assertEqual(interrupt_payload["event"]["customer_name"], "Ananya")
            self.assertFalse(self.csv_path.exists())

            resumed = eventora_graph.graph.invoke(Command(resume="yes"), config)

        self.assertTrue(resumed["approved"])
        self.assertTrue(resumed["saved"])
        self.assertIn("does not confirm any vendor booking", resumed["reply"].lower())

        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["customer_name"], "Ananya")
        self.assertEqual(rows[0]["guest_count"], "300")
        self.assertEqual(rows[0]["services"], "venue, catering, decoration, photography")

    def test_no_approval_path_does_not_save_row(self):
        draft = eventora_graph.ExtractedEventDraft(
            customer_name="Kiran",
            event_type="corporate event",
            event_date="15 February 2027",
            location="Hyderabad",
            guest_count=120,
            budget=500000,
            services=["venue", "catering"],
        )
        config = {"configurable": {"thread_id": "no-thread-1"}}

        with (
            patch.object(eventora_graph, "extractor", FakeExtractor([draft])),
            patch.object(eventora_graph, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            paused = eventora_graph.graph.invoke(
                {"message": "Corporate event for Kiran in Hyderabad"},
                config,
            )
            self.assertIn("__interrupt__", paused)

            resumed = eventora_graph.graph.invoke(Command(resume="no"), config)

        self.assertFalse(resumed["approved"])
        self.assertFalse(resumed["saved"])
        self.assertIn("did not save", resumed["reply"].lower())
        self.assertFalse(self.csv_path.exists())

    def test_incomplete_details_stop_before_interrupt(self):
        incomplete = eventora_graph.ExtractedEventDraft(
            customer_name="Priya",
            event_type="birthday",
            event_date=None,
            location="Unknown",
            guest_count=None,
            budget=None,
            services=[],
        )
        config = {"configurable": {"thread_id": "incomplete-thread-1"}}

        with (
            patch.object(eventora_graph, "extractor", FakeExtractor([incomplete])),
            patch.object(eventora_graph, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            result = eventora_graph.graph.invoke(
                {"message": "Hi, I am Priya planning a birthday"},
                config,
            )

        self.assertNotIn("__interrupt__", result)
        self.assertIn("missing details", result["reply"].lower())
        self.assertIn("event date", result["reply"].lower())
        self.assertIn("location", result["reply"].lower())
        self.assertFalse(self.csv_path.exists())

    def test_invalid_guest_count_and_budget_report_clear_errors(self):
        invalid = eventora_graph.ExtractedEventDraft(
            customer_name="Rohan",
            event_type="engagement",
            event_date="10 March 2027",
            location="Visakhapatnam",
            guest_count=0,
            budget=-25000,
            services=["catering"],
        )
        config = {"configurable": {"thread_id": "invalid-thread-1"}}

        with (
            patch.object(eventora_graph, "extractor", FakeExtractor([invalid])),
            patch.object(eventora_graph, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            result = eventora_graph.graph.invoke(
                {"message": "Engagement for 0 guests and -25000 budget"},
                config,
            )

        self.assertNotIn("__interrupt__", result)
        self.assertIn("guest count (0) must be at least 1", result["reply"].lower())
        self.assertIn("budget (-25000.0) must be greater than 0", result["reply"].lower())
        self.assertFalse(self.csv_path.exists())

    def test_duplicate_request_is_not_saved_twice(self):
        draft1 = eventora_graph.ExtractedEventDraft(
            customer_name="Ananya",
            event_type="wedding",
            event_date="20 January 2027",
            location="Vijayawada",
            guest_count=300,
            budget=1200000,
            services=["venue", "catering"],
        )
        draft2 = eventora_graph.ExtractedEventDraft(
            customer_name="Ananya",
            event_type="wedding",
            event_date="20 January 2027",
            location="Vijayawada",
            guest_count=300,
            budget=1200000,
            services=["venue", "catering"],
        )

        with (
            patch.object(eventora_graph, "extractor", FakeExtractor([draft1, draft2])),
            patch.object(eventora_graph, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            c1 = {"configurable": {"thread_id": "dup-thread-1"}}
            eventora_graph.graph.invoke({"message": "First submission"}, c1)
            first_res = eventora_graph.graph.invoke(Command(resume="yes"), c1)

            c2 = {"configurable": {"thread_id": "dup-thread-2"}}
            eventora_graph.graph.invoke({"message": "Duplicate submission"}, c2)
            second_res = eventora_graph.graph.invoke(Command(resume="yes"), c2)

        self.assertTrue(first_res["saved"])
        self.assertFalse(second_res["saved"])
        self.assertIn("no duplicate row was added", second_res["reply"].lower())

        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)

    def test_checkpoint_thread_isolation(self):
        draft_a = eventora_graph.ExtractedEventDraft(
            customer_name="Meera",
            event_type="birthday",
            event_date="5 April 2027",
            location="Guntur",
            guest_count=80,
            budget=150000,
            services=["venue", "decoration"],
        )
        draft_b = eventora_graph.ExtractedEventDraft(
            customer_name="Vikram",
            event_type="reception",
            event_date="18 May 2027",
            location="Tirupati",
            guest_count=200,
            budget=600000,
            services=["catering", "photography"],
        )

        thread_a = {"configurable": {"thread_id": "iso-thread-a"}}
        thread_b = {"configurable": {"thread_id": "iso-thread-b"}}

        with (
            patch.object(eventora_graph, "extractor", FakeExtractor([draft_a, draft_b])),
            patch.object(eventora_graph, "save_event_request", side_effect=self._save_to_temp_csv),
        ):
            pause_a = eventora_graph.graph.invoke({"message": "Meera birthday"}, thread_a)
            pause_b = eventora_graph.graph.invoke({"message": "Vikram reception"}, thread_b)

            self.assertEqual(pause_a["__interrupt__"][0].value["event"]["customer_name"], "Meera")
            self.assertEqual(pause_b["__interrupt__"][0].value["event"]["customer_name"], "Vikram")

            res_b = eventora_graph.graph.invoke(Command(resume="no"), thread_b)
            res_a = eventora_graph.graph.invoke(Command(resume="yes"), thread_a)

        self.assertFalse(res_b["approved"])
        self.assertTrue(res_a["approved"])

        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["customer_name"], "Meera")

    def test_app_cli_yes_and_no_flow(self):
        yes_draft = eventora_graph.ExtractedEventDraft(
            customer_name="Ananya",
            event_type="wedding",
            event_date="20 January 2027",
            location="Vijayawada",
            guest_count=300,
            budget=1200000,
            services=["venue", "catering"],
        )
        no_draft = eventora_graph.ExtractedEventDraft(
            customer_name="Dev",
            event_type="birthday",
            event_date="2 June 2027",
            location="Kakinada",
            guest_count=60,
            budget=90000,
            services=["decoration"],
        )
        inputs = iter([
            "Ananya wedding in Vijayawada",
            "maybe",
            "yes",
            "Dev birthday in Kakinada",
            "no",
            "quit",
        ])
        output = io.StringIO()

        with (
            patch.object(eventora_graph, "extractor", FakeExtractor([yes_draft, no_draft])),
            patch.object(eventora_graph, "save_event_request", side_effect=self._save_to_temp_csv),
            patch("builtins.input", side_effect=lambda _prompt="": next(inputs)),
            redirect_stdout(output),
        ):
            eventora_app.main()

        printed = output.getvalue()
        self.assertIn("Please enter 'yes' or 'no'.", printed)
        self.assertIn("OWNER / EVENT MANAGER REVIEW", printed)
        self.assertIn("Eventora: Thank you!", printed)

        with self.csv_path.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["customer_name"], "Ananya")


if __name__ == "__main__":
    unittest.main()
