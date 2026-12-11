"""Basic unit tests verifying pattern matching, keyword intents, and fallbacks."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chatbot import RuleBasedChatbot


class TestRuleBasedChatbot(unittest.TestCase):
    def setUp(self):
        self.bot = RuleBasedChatbot(seed=42)

    def test_pattern_matching_name(self):
        reply, intent = self.bot.get_response("Hi, my name is Aarav!")
        self.assertEqual(intent, "name_intro")
        self.assertIn("Aarav", reply)

    def test_pattern_matching_mood(self):
        reply, intent = self.bot.get_response("I feel happy today")
        self.assertEqual(intent, "mood_positive")
        self.assertIn("happy", reply)

    def test_topics_keyword_mapping(self):
        cases = [
            ("Hello there!", "greeting"),
            ("I am learning Python functions and regex", "python_coding"),
            ("Any study tips for my exam?", "study_tips"),
            ("How is the weather outside?", "weather"),
            ("Tell me a funny joke", "jokes"),
            ("bye!", "goodbye"),
        ]
        for text, expected_intent in cases:
            _, intent = self.bot.get_response(text)
            self.assertEqual(intent, expected_intent, msg=f"Failed for input: {text!r}")

    def test_fallback_response(self):
        reply, intent = self.bot.get_response("Quantum entanglement of purple bananas")
        self.assertEqual(intent, "fallback")
        self.assertTrue(len(reply) > 0)


if __name__ == "__main__":
    unittest.main()
