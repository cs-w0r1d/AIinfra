"""CPU-only checks for the open-loop measurement contract and the tiny grammar."""
from contextlib import redirect_stdout, redirect_stderr
from email.message import Message
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_labs import serve_bench as bench
from labs import grammar


class GrammarTests(unittest.TestCase):
    def test_whole_token_and_stop(self):
        self.assertEqual(grammar.allowed('{"ok":'), ("true", "false", "tr"))
        self.assertEqual(grammar.allowed('{"ok":tr'), ("ue}",))
        for text in grammar.ANSWERS:
            self.assertEqual(grammar.allowed(text), (grammar.EOS,))
            self.assertEqual(grammar.allowed(text[:-1]), ("}",))
        self.assertEqual(grammar.allowed('{"ok":trueX'), ())

    def test_cache_cost_is_amortized_across_requests(self):
        once, many = grammar.experiment(1), grammar.experiment(100)
        self.assertEqual(once["naive_checks"], many["cached_checks"])
        self.assertEqual(many["naive_checks"], 100 * many["cached_checks"])
        self.assertEqual(many["output"], {"ok": True})


def stream(usage, done=True):
    content = [b': hello', b'data: {"choices":[{"text":""}]}',
               b'data: {"choices":[{"text":"a b"}]}',
               b'data: ' + json.dumps({"usage": usage}).encode()]
    if done:
        content.append(b"data: [DONE]")
    response = BytesIO(b"\n\n".join(content) + b"\n\n")
    response.status = 200
    response.headers = Message()
    response.headers["Content-Type"] = "text/event-stream"
    return response


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(model="lab", prefix="warm", apc="on", workers=2,
                                    requests=4, rps=4, max_tokens=2, min_pass=0.95,
                                    first_ms=100, done_ms=200, max_lag_ms=25)
        self.usage = {"prompt_tokens": 128, "completion_tokens": 2,
                      "prompt_tokens_details": {"cached_tokens": 112}}

    def test_cold_and_warm_differ_only_in_namespace(self):
        warmup, long, short = (bench.payload(self.args, "abc", i) for i in (-4, 0, 1))
        self.assertEqual(warmup["prompt"][:-16], long["prompt"][:-16])
        self.assertNotEqual(warmup["prompt"][-16:], long["prompt"][-16:])
        self.assertNotEqual(short["prompt"][0], long["prompt"][0])
        self.assertEqual(warmup["cache_salt"], long["cache_salt"])
        self.args.prefix = "cold"
        cold = bench.payload(self.args, "abc", 0)
        self.assertNotEqual(cold["cache_salt"], bench.payload(self.args, "abc", 1)["cache_salt"])
        self.assertNotEqual(cold.pop("cache_salt"), long.pop("cache_salt"))
        self.assertEqual(cold, long)

    def test_latency_from_due_and_no_invented_gap(self):
        with patch.object(bench.time, "perf_counter", side_effect=[10, 11, 12, 13]):
            row = bench.read_stream(stream(self.usage), 9, 128, 2)
        self.assertEqual((row["first_ms"], row["done_ms"]), (2000, 4000))
        self.assertIsNone(row["max_chunk_gap_ms"])
        self.assertEqual((row["chunks"], row["output_tokens"]), (1, 2))

    def test_reject_invalid_and_incomplete_evidence(self):
        for response in [stream(None), stream(self.usage, False),
                         stream(dict(self.usage, completion_tokens=1)),
                         stream(dict(self.usage, prompt_tokens=129)),
                         stream(dict(self.usage, prompt_tokens_details=None)),
                         stream(dict(self.usage, prompt_tokens_details={"cached_tokens": 129}))]:
            with self.assertRaises(ValueError):
                bench.read_stream(response, 0, 128, 2)

    def test_account_for_lag_errors_and_drain(self):
        def fake(args, run, rid, start, offset):
            length = len(bench.payload(args, run, rid)["prompt"])
            row = dict(rid=rid, offset_s=offset, lag_ms=30 if rid == 2 else 0,
                       prompt_tokens=length)
            if rid == 1:
                return dict(row, error="HTTP 503")
            return dict(row, cached_tokens=0, first_ms=99, done_ms=201 if rid == 3 else 199,
                        output_tokens=2)

        with patch.object(bench, "measure", fake), patch.object(bench.time, "sleep"), \
                patch.object(bench.time, "perf_counter", side_effect=[1, 2, 3, 3, 3.25, 3.5, 3.75, 5]):
            report = bench.benchmark(self.args)
        self.assertEqual([r["offset_s"] for r in report["rows"]], [0, 0.25, 0.5, 0.75])
        stats = report["stats"]["all"]
        self.assertEqual((stats["passed"], stats["failed"], stats["pass_rate"]), (2, 1, 0.5))
        self.assertEqual((report["seconds"], stats["goodput_rps"]), (2, 1))
        self.assertIn("client too late", report["issues"])
        self.assertIn("SLO missed", report["issues"])
        self.assertIn("unexpected cache result: long", report["issues"])

    def test_do_not_replace_evidence(self):
        with TemporaryDirectory() as folder, redirect_stderr(StringIO()):
            path = Path(folder) / "old.json"
            path.write_text("old", encoding="utf-8")
            with self.assertRaises(SystemExit):
                bench.main(["--model", "lab", "--apc", "on", "--prefix", "cold",
                            "--json", str(path)])
            self.assertEqual(path.read_text(encoding="utf-8"), "old")

    def test_loopback_mock(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(bench.main(["--self-test"]), 0)


if __name__ == "__main__":
    unittest.main()
