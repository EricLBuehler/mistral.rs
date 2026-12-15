import io
import json
import unittest
from unittest.mock import patch

from scripts import bench_c1_serving as bench


class DecodeIntervalTests(unittest.TestCase):
    def measure(self, chunks, tokens):
        events = [{"choices": [{"text": chunk}]} for chunk in chunks]
        events.append({"usage": {"prompt_tokens": 1, "completion_tokens": tokens}})
        stream = io.BytesIO(
            b"".join(b"data: " + json.dumps(event).encode() + b"\n" for event in events)
            + b"data: [DONE]\n"
        )
        with (
            patch.object(bench.urllib.request, "urlopen", return_value=stream),
            patch.object(bench.time, "perf_counter", side_effect=range(len(chunks) + 2)),
        ):
            return bench.request("http://localhost", "test", [1], tokens)

    def test_single_output_token_has_no_decode_interval(self):
        with self.assertRaisesRegex(RuntimeError, "decode interval"):
            self.measure(["a"], 1)

    def test_coalesced_output_has_no_decode_interval(self):
        with self.assertRaisesRegex(RuntimeError, "decode interval"):
            self.measure(["abc"], 3)

    def test_measured_interval_excludes_first_token(self):
        result = self.measure(["a", "bc"], 3)
        self.assertEqual(result["tpot_seconds"], 0.5)
        self.assertEqual(result["decode_tokens_per_second"], 2.0)
