import unittest
from unittest.mock import patch

from src.local_pipeline import OllamaClient, checked_reader_response


class ReaderTests(unittest.TestCase):
    def test_accepts_supplied_citation(self):
        response = checked_reader_response(
            {"answer": "The charter lists an owner.", "citations": ["[CHARTER]", "CHARTER"],
             "abstained": False}, {"CHARTER"},
        )
        self.assertFalse(response["abstained"])
        self.assertEqual(response["citations"], ["CHARTER"])

    def test_rejects_malformed_and_unsupported_answers(self):
        for changes in (
            {"citations": []}, {"citations": ["CHARTER", "OTHER"]}, {"citations": None},
            {"citations": "CHARTER"}, {"abstained": "false"}, {"answer": " "},
            {"parse_error": True}, {"abstained": True},
        ):
            with self.subTest(changes=changes):
                parsed = {"answer": "An owner.", "citations": ["CHARTER"], "abstained": False}
                response = checked_reader_response(parsed | changes, {"CHARTER"})
                self.assertTrue(response["abstained"])
                self.assertEqual(response["citations"], [])

    @patch.object(OllamaClient, "post", return_value={"response": "[]"})
    def test_non_object_json_is_parse_error(self, _post):
        parsed, _ = OllamaClient().generate_json("test-model", "test prompt")
        self.assertTrue(parsed["parse_error"])
