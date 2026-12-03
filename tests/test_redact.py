"""Unit tests for the PII redaction stage."""
import sys
import os
import re
import unittest
from datasets import Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from redact import redact_line, scan_batch, process_dataset_pii


def redact_text(text, namemap, bare_senders=False):
    return redact_line(text, namemap, bare_senders)[0]


class TestRedact(unittest.TestCase):

    def test_redact_email(self):
        namemap = {"map": {}, "count": 0}
        text = "Contact me at user.name@example.org or info@dandelionafrica.org please."
        redacted = redact_text(text, namemap)
        self.assertEqual(redacted, "Contact me at [EMAIL] or [EMAIL] please.")

    def test_redact_phone_international(self):
        namemap = {"map": {}, "count": 0}
        text = "Call +1 (555) 234-5678 or 555-876-5432 today."
        redacted = redact_text(text, namemap)
        self.assertNotIn("555) 234-5678", redacted)
        self.assertNotIn("555-876-5432", redacted)
        self.assertEqual(redacted.count("[PHONE]"), 2)

    def test_redact_phone_kenyan(self):
        namemap = {"map": {}, "count": 0}
        text = "Reach Sister Nancy at +254 712 345 678 or 07560080089."
        redacted = redact_text(text, namemap)
        self.assertNotIn("254 712 345 678", redacted)
        self.assertNotIn("07560080089", redacted)
        self.assertEqual(redacted.count("[PHONE]"), 2)

    def test_redact_phone_other_formats(self):
        """Dots as separators, other country codes and local groupings (formats from ai4privacy)."""
        for number in ("+44 71.936 5576", "0041 41-415 8148", "+12-212.753 9531", "03594.171179", "0629 48522154",
                       "(97) 2525 0652", "0712.345.678", "+254.722.123.456", "(415) 555.0123"):
            self.assertEqual(redact_text(f"Call {number}. Thanks", {"map": {}, "count": 0}), "Call [PHONE]. Thanks",
                             number)

    def test_numbers_that_are_not_phones_stay(self):
        """Dates, times, amounts and counts keep their digits, also when written with dots."""
        for text in ("On 02.04.2024 at 09.30 we met 120 women.", "Sessions on 01.02.2024 10.30 and 07.03.2024 11.00",
                     "At 07.11.2024 09:30 we paid 1.500 shillings.", "Between 2019 and 2023, 1,250 people came.",
                     "The 05-11-2024 meeting used 0.25 litres.", "Totals 120 340 560 780 900", "ID 23456789"):
            self.assertEqual(redact_text(text, {"map": {}, "count": 0}), text)

    def test_redact_email_with_accents(self):
        text = "Write to balsamà@aol.com or octávio.kyramarios@aol.com."
        self.assertEqual(redact_text(text, {"map": {}, "count": 0}), "Write to [EMAIL] or [EMAIL].")

    def test_mister_and_madame_titles(self):
        redacted = redact_text("Mister Vanderlei Greppi and Madame Ntaniela came.", {"map": {}, "count": 0})
        self.assertEqual(redacted, "Mister Person0 and Madame Person1 came.")

    def test_sender_anonymization_and_body_mentions(self):
        namemap = {"map": {}, "count": 0}
        line1 = "[12/03/24, 10:15:22] Grace Wanjiru: We served 40 women at the dispensary today."
        red1 = redact_text(line1, namemap)
        self.assertTrue(red1.startswith("[12/03/24, 10:15:22] Person0: "))
        self.assertNotIn("Grace Wanjiru", red1)

        line2 = "12/03/2024, 10:16 - John Doe: I spoke with Grace Wanjiru earlier about the medicine."
        red2 = redact_text(line2, namemap)
        self.assertTrue(red2.startswith("12/03/2024, 10:16 - Person1: "))
        self.assertIn("Person0", red2)
        self.assertNotIn("Grace Wanjiru", red2)

    def test_sender_after_line_without_colon(self):
        """A sender label on a later line is found even when an earlier line has no colon."""
        namemap = {"map": {}, "count": 0}
        redacted = redact_text("Hello team\n[1/1/24, 9:00] Grace: we held the outreach", namemap)
        self.assertEqual(redacted, "Hello team\n[1/1/24, 9:00] Person0: we held the outreach")

    def test_heading_without_timestamp_is_not_a_sender(self):
        """'Update:' at the start of a line is a heading, not a person, unless bare sender labels are enabled."""
        text = "Update: 40 women came.\nNext Update will follow."
        self.assertEqual(redact_text(text, {"map": {}, "count": 0}), text)

    def test_bare_senders_for_dialogue_datasets(self):
        redacted = redact_text("Amanda: hi\nTom: hey Amanda", {"map": {}, "count": 0}, bare_senders=True)
        self.assertEqual(redacted, "Person0: hi\nPerson1: hey Person0")

    def test_excluded_headers_preserved(self):
        namemap = {"map": {}, "count": 0}
        text = "SUBREDDIT: KenyaHealth\nTITLE: Outreach Report\nPOST: Everything went well."
        redacted = redact_text(text, namemap, bare_senders=True)
        self.assertIn("SUBREDDIT:", redacted)
        self.assertIn("TITLE:", redacted)
        self.assertIn("POST:", redacted)
        self.assertNotIn("Person0", redacted)

    def test_scan_batch(self):
        batch = {
            "text": [
                "Alice: My email is alice@test.com",
                "Bob: Call me at +254712345678",
            ]
        }
        res = scan_batch(batch)
        self.assertIn("text", res)
        self.assertEqual(len(res["text"]), 2)
        self.assertNotIn("alice@test.com", res["text"][0])
        self.assertNotIn("+254712345678", res["text"][1])

    def test_names_learned_anywhere_in_a_long_dataset(self):
        """A name introduced in the last of 1,200 messages is also hidden in the first."""
        texts = ["Thanks Rose for the tea."] + ["ok"] * 1198 + ["Hi all, Rose Njeri here."]
        processed = process_dataset_pii(Dataset.from_dict({"text": texts}))
        self.assertNotIn("Rose", processed[0]["text"])
        self.assertNotIn("Rose", processed[-1]["text"])

    def test_facility_and_its_listed_name_share_an_alias(self):
        """'Rongai Health Centre' and a bare 'Rongai' (on the place list) are one place, in either order."""
        for texts in (["We met at Rongai Health Centre.", "The Rongai team did well."],
                      ["The Rongai team did well.", "We met at Rongai Health Centre."]):
            res = scan_batch({"text": texts})
            aliases = [re.findall(r"Place\d+", t) for t in res["text"]]
            self.assertEqual(len(aliases[0]), 1)
            self.assertEqual(aliases[0], aliases[1], res["text"])
            self.assertNotIn("Rongai", " ".join(res["text"]))
        # the town and the facility are still two items when one message names both (as the TA's key counts them)
        self.assertEqual(scan_batch({"text": ["From Rongai to Rongai Health Centre and Rongai Health Centre."]})
                         ["pii_count"], [2])

    def test_unlisted_one_word_facility_stem_is_not_remembered(self):
        """'General Hospital' is hidden as a whole, but 'General' alone stays an ordinary word."""
        res = scan_batch({"text": ["She went to General Hospital.", "The General meeting is on Monday."]})
        self.assertNotIn("General Hospital", res["text"][0])
        self.assertIn("General meeting", res["text"][1])

    def test_process_dataset_pii(self):
        ds = Dataset.from_list([
            {"text": "[01/02/24, 09:00] David: We delivered supplies to the clinic."},
            {"text": "[01/02/24, 09:05] Sarah: David called me earlier."},
        ])
        processed = process_dataset_pii(ds)
        self.assertEqual(len(processed), 2)
        self.assertTrue(processed[0]["text"].startswith("[01/02/24, 09:00] Person0: "))
        self.assertTrue(processed[1]["text"].startswith("[01/02/24, 09:05] Person1: "))
        self.assertIn("Person0", processed[1]["text"])


if __name__ == "__main__":
    unittest.main()
