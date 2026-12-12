"""Loopback-only chat completion benchmark. No arguments runs a local SSE test."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import sys
from threading import Thread
import time

HOST = "127.0.0.1"
PATH = "/v1/chat/completions"
PROMPT = "Explain in English why matrix multiplication benefits from tiling."


@dataclass(frozen=True)
class Result:
    first: float  # seconds to first visible text chunk
    elapsed: float  # seconds to [DONE]
    chunks: int
    tokens: int | None


def events(response):
    """Collect data fields up to the SSE event boundary, ignoring comments."""
    fields = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            fields.append(line[5:].removeprefix(" "))
        elif not line and fields:
            yield "\n".join(fields)
            fields.clear()
    raise ValueError("missing DONE")


class StatusError(HTTPException):
    pass


def request(port, model, limit, timeout):
    payload = json.dumps({
        "model": model, "messages": [{"role": "user", "content": PROMPT}],
        "stream": True, "stream_options": {"include_usage": True},
        "temperature": 0, "max_tokens": limit,
    }).encode()
    conn = HTTPConnection(HOST, port, timeout=timeout)
    first = tokens = None
    chunks = 0
    start = time.perf_counter()
    try:
        conn.request("POST", PATH, payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise StatusError(f"HTTP {response.status}")
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected SSE")
        for data in events(response):
            now = time.perf_counter()
            if data.strip() == "[DONE]":
                if first is None:
                    raise ValueError("no visible text")
                return Result(first, now - start, chunks, tokens)
            event = json.loads(data)
            if "error" in event:
                raise ValueError("server error event")
            usage = event.get("usage")
            if usage:
                count = usage.get("completion_tokens")
                if type(count) is int and count >= 0:
                    tokens = count
            for choice in event.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if isinstance(text, str) and text:
                    if first is None:
                        first = now - start
                    chunks += 1
    finally:
        conn.close()


def benchmark(args):
    def measure(_):
        try:
            return request(args.port, args.model, args.max_tokens, args.timeout)
        except StatusError as exc:
            return str(exc)
        except (HTTPException, OSError, ValueError, TypeError, AttributeError) as exc:
            return type(exc).__name__  # do not log response text

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(measure, range(args.requests)))
    wall = time.perf_counter() - start
    ok = []
    for index, result in enumerate(results):
        if isinstance(result, Result):
            ok.append(result)
            print(f"#{index} first_ms={1000*result.first:.2f} "
                  f"done_ms={1000*result.elapsed:.2f} chunks={result.chunks} "
                  f"completion_tokens={result.tokens}")
        else:
            print(f"#{index} failure={result}")
    print(f"success={len(ok)}/{len(results)} wall_s={wall:.4f} "
          f"requests_per_s={len(ok)/wall:.3f}")
    if ok:
        for key in ("first", "elapsed"):
            ordered = sorted(getattr(r, key) * 1000 for r in ok)
            print(key + "_ms", *(f"p{p}={ordered[math.ceil(p*len(ok)/100)-1]:.2f}"
                                  for p in (50, 95, 99)))
        if all(r.tokens is not None for r in ok):
            print(f"completion_tokens_per_s={sum(r.tokens for r in ok)/wall:.3f}")
        else:
            print("completion_tokens_per_s=unavailable")
    return 0 if len(ok) == len(results) else 1


def self_test():
    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = body["model"]
            if model == "busy" or self.path != PATH or not body["stream"]:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            self.wfile.write(b': heartbeat\r\n\r\ndata: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
            time.sleep(0.025)
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"a b"}}]}\n\n')
            time.sleep(0.015)
            self.wfile.write(b'data: {"choices":[{"delta":{"content":" c"}}]}\n\n')
            if model == "cut":
                return
            if model != "no-usage":
                self.wfile.write(b'data: {"choices":[],\ndata: "usage":{"completion_tokens":3}}\n\n')
            self.wfile.write(b'data: [DONE]\n\n')

    with ThreadingHTTPServer((HOST, 0), Mock) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            def sample(name):
                return request(server.server_port, name, 32, 3)

            row = sample("normal")
            if not (row.chunks == 2 and row.tokens == 3 and row.first >= 0.020
                    and row.elapsed - row.first >= 0.010):
                raise AssertionError(row)
            if sample("no-usage").tokens is not None:
                raise AssertionError("invented token count")
            for name, error in (("busy", HTTPException), ("cut", ValueError)):
                try:
                    sample(name)
                except error:
                    continue
                raise AssertionError(f"accepted {name}")
            print("Mock SSE OK: delayed text, 2 chunks / 3 tokens, no usage, HTTP 503, truncated stream")
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="name served by the local chat endpoint")
    parser.add_argument("--port", type=int, default=9009)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=60, help="socket timeout in seconds")
    args = parser.parse_args()
    if not args.model:
        if len(sys.argv) != 1:
            parser.error("provide --model for a benchmark or no arguments for the mock")
        self_test()
        return 0
    if not (1 <= args.port <= 65535 and 1 <= args.concurrency <= 32
            and args.requests > 0 and args.max_tokens > 0 and math.isfinite(args.timeout)
            and args.timeout > 0):
        parser.error("invalid port, concurrency (1-32), request count, token limit or timeout")
    return benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
