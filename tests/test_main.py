"""Unit tests for main.py's arguments and the facts it gives the summarizer (no models are loaded)."""
import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from main import parse_args, report_facts
from tables import build_message_table


class TestMain(unittest.TestCase):

    def test_dataset_and_out_are_required(self):
        for argv in (["-d", "x.csv"], ["-o", "outputs"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(argv)
        args = parse_args(["-d", "x.csv", "-o", "outputs"])
        self.assertEqual(args.out, "outputs")
        self.assertIsNone(args.summarizer)

    def test_report_facts_come_from_the_table(self):
        """The summarizer gets the table's final values, not the QA model's raw answers."""
        rows = [  # QA said 25 and "garden day"; the table settled on its own activity type and blanked the count
            {"message_id": 1, "text": "We held a kitchen garden training. 20 farmers came.", "original_text": "",
             "relevance": "Event", "relevance_score": 0.999, "event_type": "garden day", "participants": "25",
             "activity_category": "Farmer training", "activity_score": 0.6, "pii_count": 0, "pii_notes": ""},
            {"message_id": 2, "text": "Good morning all!", "original_text": "", "relevance": "Chit-chat",
             "relevance_score": 0.1, "event_type": "", "participants": "", "activity_category": "",
             "activity_score": 0.0, "pii_count": 0, "pii_notes": ""},
            {"message_id": 3, "text": "We trained farmers on compost.", "original_text": "", "relevance": "Event",
             "relevance_score": 0.999, "event_type": "", "participants": "", "activity_category": "Farmer training",
             "activity_score": 0.6, "pii_count": 0, "pii_notes": ""},
        ]
        messages = build_message_table(rows)
        self.assertEqual(report_facts(messages), [
            f"- Event: {messages['activity_type'][0]}",  # counts disagree (QA 25, rule 20): blank, as in the table
            f"- Event: {messages['activity_type'][2]}",
        ])
        self.assertEqual(messages["activity_type"][0], "Kitchen garden training")

    def test_report_facts_marks_duplicates(self):
        rows = [{"message_id": i, "text": "We held a kitchen garden training. 20 farmers came.", "original_text": "",
                 "relevance": "Event", "relevance_score": 0.999, "pii_count": 0, "pii_notes": ""} for i in (1, 2)]
        self.assertEqual(report_facts(build_message_table(rows)), [
            "- Event: Kitchen garden training | Attendees/Participants: 20",
            "- Event: Kitchen garden training | Attendees/Participants: 20 | possibly the same activity as an earlier "
            "report",
        ])


if __name__ == "__main__":
    unittest.main()
