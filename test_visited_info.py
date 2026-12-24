import unittest

from evaluate import extract_visited_static_info


class VisitHistoryTest(unittest.TestCase):
    def test_invalid_call_does_not_hide_later_evidence(self):
        calls = [
            {"function": {"name": "visit", "arguments": "{"}},
            {"function": {"name": "visit", "arguments": '{"url": "https://example.org/a"}'}},
            {"function": {"name": "search", "arguments": "{}"}},
        ]
        urls, count = extract_visited_static_info({"messages": [{"role": "assistant", "tool_calls": calls}]})
        self.assertEqual(count, 3)
        self.assertEqual(urls, ["https://example.org/a"])

    def test_decoded_arguments_and_repeated_urls(self):
        call = {"function": {"name": "visit", "arguments": {"url": ["a", "b", "a"]}}}
        urls, count = extract_visited_static_info({"messages": [{"role": "assistant", "tool_calls": [call]}]})
        self.assertEqual(count, 1)
        self.assertCountEqual(urls, ["a", "b"])
