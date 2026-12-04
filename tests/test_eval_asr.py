"""Unit tests for the WER scoring and the local-audio pairing in eval/eval_asr.py (no models are loaded)."""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "eval")))

from eval_asr import corpus_wer, get_normalizer, match_references, word_errors


class TestEvalAsr(unittest.TestCase):

    def test_word_errors(self):
        self.assertEqual(word_errors("a b c", "a b c"), (0, 0, 0, 3))
        self.assertEqual(word_errors("a b c", "a x c"), (1, 0, 0, 3))
        self.assertEqual(word_errors("a b c", "a c"), (0, 1, 0, 3))
        self.assertEqual(word_errors("a b c", "a b c d"), (0, 0, 1, 3))
        self.assertEqual(word_errors("kampi ya moto", "kampia motor"), (2, 1, 0, 3))
        self.assertEqual(word_errors("a b", ""), (0, 2, 0, 2))

    def test_corpus_wer_pools_the_clips(self):
        """Total edits over total reference words, not the mean of each clip's WER."""
        rate, s, d, n, words = corpus_wer(["a b c d", "e"], ["a b c d", "x"])
        self.assertEqual((s, d, n, words), (1, 0, 0, 5))
        self.assertAlmostEqual(rate, 0.2)

    def test_english_normalizer_reads_numbers_and_spelling(self):
        english = get_normalizer("english", {"centre": "center"})
        self.assertEqual(english("Forty-two women at the Health Centre."), english("42 women at the health center"))
        basic = get_normalizer("basic")
        self.assertNotEqual(basic("Forty-two women"), basic("42 women"))

    def test_references_matched_by_file_name(self):
        refs = pd.DataFrame({"message_id": [1, 2], "audio_file": ["msg02.mp4", "msg01.mp4"],
                             "transcript": ["second", "first"]})
        self.assertEqual(match_references(["d/msg01.mp4", "d/msg02.mp4"], refs, "transcript"), ["first", "second"])
        with self.assertRaises(SystemExit):
            match_references(["d/msg03.mp4"], refs, "transcript")

    def test_references_matched_by_message_id_in_file_order(self):
        refs = pd.DataFrame({"message_id": [2, 1], "transcript": ["second", "first"]})
        self.assertEqual(match_references(["d/a.wav", "d/b.wav"], refs, "transcript"), ["first", "second"])
        with self.assertRaises(SystemExit):
            match_references(["d/a.wav", "d/b.wav", "d/c.wav"], refs, "transcript")


if __name__ == "__main__":
    unittest.main()
