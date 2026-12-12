"""Open-loop vLLM completions on 127.0.0.1. No arguments run the CPU mock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import sys
from threading import Thread
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labs.stream_bench import HOST, events

PATH = "/v1/completions"
LENGTH = {"long": 2048, "short": 128}


def payload(args, run, rid):
    """Vary a token in the final 16-token block. Never change inputs between arms."""
    length = LENGTH["long" if rid % 4 == 0 else "short"]
    prompt = [32 + (i % 26) for i in range(length)]
    prompt[0] = 100 if length == LENGTH["long"] else 101
    prompt[-16] = 1000 + rid
    # Fresh namespace per run. Cold requests cannot hit even the warm-up blocks.
    salt = run if args.prefix == "warm" else f"{run}-{rid}"
    return {"model": args.model, "prompt": prompt, "cache_salt": salt,
            "stream": True, "stream_options": {"include_usage": True},
            "temperature": 0, "max_tokens": args.max_tokens, "ignore_eos": True,
            "add_special_tokens": False, "skip_special_tokens": False}


class InvalidResponse(ValueError):
    pass


def read_stream(response, due, length, limit):
    if response.status != 200:
        raise InvalidResponse(f"HTTP {response.status}")
    if response.headers.get_content_type() != "text/event-stream":
        raise InvalidResponse("expected SSE")
    usage = first = previous = max_gap = None
    chunks = 0
    for data in events(response):
        now = time.perf_counter()
        if data.strip() == "[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise InvalidResponse("error event")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            text = choice.get("text")
            if isinstance(text, str) and text:
                if first is None:
                    first = now
                else:
                    max_gap = max(max_gap or 0, (now - previous) * 1000)
                chunks += 1
                previous = now

    if not chunks or not usage:
        raise InvalidResponse("missing text or usage")
    count = usage.get("completion_tokens")
    prompt = usage.get("prompt_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if type(count) is not int or count != limit or type(prompt) is not int or prompt != length:
        raise InvalidResponse("token count mismatch")
    if type(cached) is not int or not 0 <= cached <= prompt:
        raise InvalidResponse("missing or invalid cached_tokens")
    return {"first_ms": (first - due) * 1000, "done_ms": (now - due) * 1000,
            "chunks": chunks, "max_chunk_gap_ms": max_gap, "output_tokens": count,
            "cached_tokens": cached}


def measure(args, run, rid, start, offset):
    due = start + offset
    body = payload(args, run, rid)
    length = len(body["prompt"])
    row = {"rid": rid, "offset_s": offset, "prompt_tokens": length}
    conn = HTTPConnection(HOST, args.port, timeout=args.timeout)
    try:
        encoded = json.dumps(body).encode()
        row["lag_ms"] = (time.perf_counter() - due) * 1000
        conn.request("POST", PATH, encoded, {"Content-Type": "application/json"})
        row.update(read_stream(conn.getresponse(), due, length, args.max_tokens))
    except InvalidResponse as exc:
        row["error"] = str(exc)
    except (OSError, HTTPException, ValueError, TypeError, AttributeError) as exc:
        row["error"] = type(exc).__name__  # Never record server text.
    finally:
        conn.close()
    if "error" in row:
        row["failed_ms"] = (time.perf_counter() - due) * 1000
    return row


def p95(values):
    values = sorted(values)
    return values[math.ceil(0.95 * len(values)) - 1] if values else None


def summarize(rows, seconds, args):
    ok = [r for r in rows if "error" not in r]
    passed = sum(r["first_ms"] <= args.first_ms and r["done_ms"] <= args.done_ms
                 for r in ok)
    return {"offered": len(rows), "failed": len(rows) - len(ok), "passed": passed,
            "pass_rate": passed / len(rows), "goodput_rps": passed / seconds,
            "output_tps": sum(r["output_tokens"] for r in ok) / seconds,
            "p95_first_ms": p95(r["first_ms"] for r in ok),
            "p95_done_ms": p95(r["done_ms"] for r in ok),
            "max_lag_ms": max(r["lag_ms"] for r in rows),
            "cache_fraction": (sum(r["cached_tokens"] for r in ok)
                               / sum(r["prompt_tokens"] for r in ok)) if ok else None}


def benchmark(args):
    run = secrets.token_hex(12)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "run": run,
              "config": {k: v for k, v in vars(args).items() if k != "json"},
              "warmup": [], "rows": [], "issues": []}
    for rid in (-4, -3):  # Populate both prefix families outside the measurement window.
        row = measure(args, run, rid, time.perf_counter(), 0)
        report["warmup"].append(row)
        if "error" in row or row["cached_tokens"]:
            report["issues"].append("warmup failed or namespace already cached")
            return report

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        start = time.perf_counter()
        futures = []
        for rid in range(args.requests):
            offset = rid / args.rps
            time.sleep(max(0, start + offset - time.perf_counter()))
            # Enqueue on schedule even if all workers are busy. Charge lateness to the request.
            futures.append(workers.submit(measure, args, run, rid, start, offset))
        rows = [future.result() for future in futures]
    seconds = max(args.requests / args.rps, time.perf_counter() - start)
    report.update(rows=rows, seconds=seconds, stats={"all": summarize(rows, seconds, args)})
    for group, length in LENGTH.items():
        subset = [r for r in rows if r["prompt_tokens"] == length]
        report["stats"][group] = summarize(subset, seconds, args)
    issues = report["issues"]
    stats = report["stats"]
    if stats["all"]["failed"]:
        issues.append("failed requests")
    if stats["all"]["max_lag_ms"] > args.max_lag_ms:
        issues.append("client too late")
    if any(stats[group]["pass_rate"] < args.min_pass for group in LENGTH):
        issues.append("SLO missed")
    expect_hits = args.prefix == "warm" and args.apc == "on"
    for group in LENGTH:
        fraction = stats[group]["cache_fraction"]
        if fraction is None or (fraction > 0) != expect_hits:
            issues.append(f"unexpected cache result: {group}")
    return report


def self_test(args):
    seen = set()

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = request["prompt"]
            key = request["cache_salt"], tuple(prompt[:-16])
            cached = len(prompt) - 16 if key in seen else 0
            seen.add(key)
            usage = {"prompt_tokens": len(prompt), "completion_tokens": request["max_tokens"],
                     "prompt_tokens_details": {"cached_tokens": cached}}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b': comment\n\ndata: {"choices":[{"text":""}]}\n\n')
            self.wfile.write(b'data: {"choices":[{"text":"a b"}]}\n\n')
            self.wfile.write(b'data: {"choices":[{"text":" c"}]}\n\n')
            self.wfile.write(f'data: {json.dumps({"usage": usage})}\n\ndata: [DONE]\n\n'.encode())

    with ThreadingHTTPServer((HOST, 0), Mock) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            args.port, args.model, args.apc = server.server_port, "mock", "on"
            args.requests, args.rps, args.max_tokens = 4, 50, 3
            args.max_lag_ms = args.first_ms = args.done_ms = 5000
            for args.prefix in ("cold", "warm"):
                report = benchmark(args)
                assert not report["issues"], report
                for row in report["rows"]:
                    expected = row["prompt_tokens"] - 16 if args.prefix == "warm" else 0
                    assert row["cached_tokens"] == expected and row["chunks"] == 2
        finally:
            server.shutdown()
            thread.join()
    print("CPU mock OK: cold/warm salts, scheduled requests, 2 chunks / 3 tokens")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", help="local vLLM alias (e.g. lab)")
    parser.add_argument("--port", type=int, default=9009)
    parser.add_argument("--apc", choices=("on", "off"), help="declared server prefix-cache setting")
    parser.add_argument("--prefix", choices=("cold", "warm"), help="unique or shared cache salt")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--rps", type=float, default=4, help="scheduled requests/s")
    parser.add_argument("--workers", type=int, default=32, help="HTTP worker threads")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=60, help="socket timeout (seconds)")
    parser.add_argument("--first-ms", type=float, default=500)
    parser.add_argument("--done-ms", type=float, default=3000)
    parser.add_argument("--min-pass", type=float, default=0.95, help="required fraction in each group")
    parser.add_argument("--max-lag-ms", type=float, default=25)
    parser.add_argument("--json", type=Path, help="new file for config, warmup and raw rows")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if not argv or argv == ["--self-test"]:
        self_test(args)
        return 0
    if args.self_test or not (args.model and args.apc and args.prefix and args.json):
        parser.error("use --self-test alone or supply --model --apc --prefix --json")
    if not (1 <= args.port <= 65535 and 4 <= args.requests <= 10000 and
            0.1 <= args.rps <= 200 and 1 <= args.workers <= 64 and
            1 <= args.max_tokens <= 1024 and 0 <= args.min_pass <= 1 and
            all(0 < v < math.inf for v in (args.first_ms, args.done_ms,
                                           args.max_lag_ms, args.timeout))):
        parser.error("check limits: requests 4..10000, rps 0.1..200, workers 1..64, "
                     "max-tokens 1..1024, min-pass 0..1, valid port and positive timings")
    try:
        with args.json.open("x", encoding="utf-8") as out:
            report = benchmark(args)
            json.dump(report, out, indent=2, allow_nan=False)
    except OSError as exc:
        parser.error(str(exc))
    print(json.dumps({"stats": report.get("stats"), "issues": report["issues"]}, indent=2))
    return int(bool(report["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
