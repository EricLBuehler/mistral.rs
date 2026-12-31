"""Opt-in conformance against a local FP16 SystemOne server with the NVIDIA BF16 weights."""

import os
import unittest
from urllib.error import HTTPError

from examples.server.nemotron_decision import QUESTIONS, decide

# Dense PyTorch FP32 reference at NVIDIA revision cb83b363e8cbef0b2345a5f656eee0c5fc820146.
REFERENCE = {
    1: (430, 0.99890, 0.0018, [0.5845, 0.4021, 0.0133]),
    3: (302, 0.99848, 0.0027, [0.5392, 0.4393, 0.0215]),
}
PROBABILITY_TOLERANCE = 0.015
ORDER_TOLERANCE = 0.001


@unittest.skipUnless(os.environ.get("NEMOTRON_SERVER_TEST") == "1", "requires local server")
class NemotronDecision(unittest.TestCase):
    def test_reference(self):
        for size, (tokens, refund, cancel, urgency) in REFERENCE.items():
            with self.subTest(size=size):
                result = decide(QUESTIONS, size)
                self.assertEqual(result["usage"]["input_tokens"], tokens)
                self.assertEqual(result["usage"]["output_tokens"], 0)
                answers = result["answers"]
                self.assertEqual(answers["intent"]["choice"], "refund")
                self.assertAlmostEqual(
                    answers["intent"]["probabilities"]["refund"], refund, delta=PROBABILITY_TOLERANCE
                )
                self.assertAlmostEqual(answers["cancel"]["noul"], cancel, delta=PROBABILITY_TOLERANCE)
                for i, expected in enumerate(urgency):
                    self.assertAlmostEqual(
                        answers["urgency"]["probabilities"][str(i)], expected, delta=PROBABILITY_TOLERANCE
                    )

    def test_packed_isolation(self):
        original = decide(QUESTIONS, len(QUESTIONS))["answers"]["urgency"]["score"]
        changed = dict(reversed(QUESTIONS.items()))
        changed["cancel"] = {"type": "noul", "instructions": "Is the message a question?"}
        actual = decide(changed, len(changed))["answers"]["urgency"]["score"]
        self.assertAlmostEqual(actual, original, delta=ORDER_TOLERANCE)

    def test_invalid_questions(self):
        invalid = [
            {"type": "text", "instructions": "Extract the account number."},
            {**QUESTIONS["intent"], "multiple": True},
            {**QUESTIONS["intent"], "criteria": {str(i): None for i in range(257)}},
            {"type": "noul", "instructions": "Test <SPECIAL_100>"},
        ]
        for question in invalid:
            with self.subTest(kind=question["type"]):
                with self.assertRaises(HTTPError) as error:
                    decide({"invalid": question}, 1)
                self.assertEqual(error.exception.code, 400)
