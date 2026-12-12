"""Loopback HTTP/SSE admission-control experiment. No GPU or model involved."""
import argparse
import asyncio
from contextlib import suppress
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
import statistics

HOST = "127.0.0.1"
WORKERS = 2
WINDOW = 600  # ms of offered traffic, exclusive end
DELAYS = {"fast": [6, 6, 6], "slow": [32, 26, 26]}  # ms before each chunk
WARMUP = [(-3, 0, "fast"), (-2, 0, "slow")]


def traffic(trial):
    """Identical plans within a pair, rotating slow positions across trials."""
    plan = []
    for wave in range(3):
        for j, offset in enumerate([*range(0, 48, 4), 110, 140]):
            slow = j < 12 and (j + trial + wave) % 4 == 0
            plan.append((len(plan), 200 * wave + offset, "slow" if slow else "fast"))
    return plan


@dataclass
class Record:
    rid: int
    kind: str
    planned_ms: int
    status: int
    launch_lag_ms: float
    e2e_ms: float
    ttft_ms: float | None
    queue_ms: float | None
    service_ms: float | None
    passed: bool


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def clock():
    return asyncio.get_running_loop().time()


class Gateway:
    """One event loop, no await between the capacity check and reservation."""

    def __init__(self, plan, waiting):
        self.kinds = {rid: kind for rid, _, kind in plan}
        self.limit = None if waiting is None else WORKERS + waiting
        self.slots = asyncio.Semaphore(WORKERS)
        self.resident = self.running = self.peak = self.peak_running = 0
        self.tasks = []
        self.metrics = {}

    def accept(self, reader, writer):
        self.tasks.append(asyncio.create_task(self.handle(reader, writer)))

    async def handle(self, reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            rid = int(head.split(b" ", 2)[1].removeprefix(b"/"))
            delays = DELAYS[self.kinds[rid]]
            available = clock()
            if self.limit is not None and self.resident >= self.limit:
                writer.write(b"HTTP/1.0 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n")
                await writer.drain()
                return
            self.resident += 1
            self.peak = max(self.peak, self.resident)
            try:
                async with self.slots:
                    started = clock()
                    self.running += 1
                    self.peak_running = max(self.peak_running, self.running)
                    try:
                        writer.write(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                        await writer.drain()
                        for seq, delay in enumerate(delays):
                            await asyncio.sleep(delay / 1000)
                            writer.write(f"data: {rid}/{seq}\n\n".encode())
                            await writer.drain()
                        self.metrics[rid] = (1000 * (started - available),
                                             1000 * (clock() - started))
                        writer.write(b"data: [DONE]\n\n")
                        await writer.drain()
                    finally:
                        self.running -= 1
            finally:
                self.resident -= 1
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()


async def fetch(port, gateway, epoch, item, args):
    rid, offset, kind = item
    target = epoch + offset / 1000
    while clock() < target:
        await asyncio.sleep(max(0, target - clock()))
    launched = clock()
    reader, writer = await asyncio.open_connection(HOST, port)
    try:
        writer.write(f"GET /{rid} HTTP/1.0\r\nHost: {HOST}\r\n\r\n".encode())
        await writer.drain()
        header = await reader.readuntil(b"\r\n\r\n")
        status = int(header.split(b" ", 2)[1])
        first = queue = service = None
        if status == 200:
            for seq in range(len(DELAYS[kind])):
                event = await reader.readuntil(b"\n\n")
                if seq == 0:
                    first = 1000 * (clock() - target)
                require(event == f"data: {rid}/{seq}\n\n".encode(), "mixed or missing SSE chunk")
            require(await reader.readuntil(b"\n\n") == b"data: [DONE]\n\n", "missing DONE")
            queue, service = gateway.metrics[rid]
        else:
            require(status == 429, "unexpected HTTP status")
        e2e = 1000 * (clock() - target)
        lag = 1000 * (launched - target)
        passed = status == 200 and first <= args.ttft and e2e <= args.e2e
        require(await reader.read() == b"", "trailing content")
        return Record(rid, kind, offset, status, lag, e2e, first, queue, service, passed)
    finally:
        writer.close()
        with suppress(ConnectionError):
            await writer.wait_closed()


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def summarize(rows, seconds):
    done = [r for r in rows if r.status == 200]
    rejected = [r for r in rows if r.status == 429]
    passed = sum(r.passed for r in rows)
    out = dict(offered=len(rows), completed=len(done), rejected=len(rejected), passed=passed,
               pass_pct=100 * passed / len(rows), goodput_rps=passed / seconds,
               completed_rps=len(done) / seconds,
               lag_p95_ms=p95([r.launch_lag_ms for r in rows]),
               reject_p95_ms=p95([r.e2e_ms for r in rejected]))
    for field in ("queue", "service", "ttft", "e2e"):
        out[field + "_p95_ms"] = p95([getattr(r, field + "_ms") for r in done])
    return out


async def run(plan, waiting, args, warm=False):
    gateway = Gateway(plan, waiting)
    clients = []
    async with await asyncio.start_server(gateway.accept, HOST, 0) as server:
        port = server.sockets[0].getsockname()[1]
        epoch = clock() + 0.01
        try:
            async with asyncio.timeout(10):
                async with asyncio.TaskGroup() as group:
                    for item in plan:
                        clients.append(group.create_task(fetch(port, gateway, epoch, item, args)))
        finally:
            server.close()
            if gateway.tasks:
                # Let the last writer finish closing normally before aborting stragglers.
                _, pending = await asyncio.wait(gateway.tasks, timeout=1)
                for task in pending:
                    task.cancel()
            settled = await asyncio.gather(*gateway.tasks, return_exceptions=True)
            await server.wait_closed()
    require(all(result is None for result in settled), "server task failed or cancelled")
    rows = [task.result() for task in clients]
    require(len(rows) == len(gateway.tasks) == len({r.rid for r in rows}), "lost request")
    require(gateway.running == gateway.resident == 0, "slot leak")
    require(gateway.peak_running <= WORKERS, "worker limit exceeded")
    if gateway.limit is not None:
        require(gateway.peak <= gateway.limit, "admission limit exceeded")
    else:
        require(all(r.status == 200 for r in rows), "unlimited policy rejected a request")
    require(set(gateway.metrics) == {r.rid for r in rows if r.status == 200}, "accounting error")
    for r in rows:
        if r.status == 200:
            require(0 <= r.launch_lag_ms <= r.ttft_ms <= r.e2e_ms, "invalid client timeline")
            require(min(r.queue_ms, r.service_ms) >= 0 and
                    r.launch_lag_ms + r.queue_ms + r.service_ms <= r.e2e_ms + 1e-6,
                    "invalid server timeline")
        else:
            require(not r.passed and r.ttft_ms is None, "reject counted as success")
    if warm:
        require(all(r.status == 200 for r in rows), "warmup failure")
        return
    seconds = max(WINDOW, max(r.planned_ms + r.e2e_ms for r in rows)) / 1000
    stats = {label: summarize([r for r in rows if label in ("all", r.kind)], seconds)
             for label in ("all", "fast", "slow")}
    return dict(waiting=waiting, seconds=seconds, peak_resident=gateway.peak,
                peak_running=gateway.peak_running, stats=stats, rows=[asdict(r) for r in rows])


async def experiment(args):
    config = dict(workers=WORKERS, window_ms=WINDOW, delays_ms=DELAYS,
                  warmup=WARMUP, repeats=args.repeats, waiting=args.waiting,
                  ttft_limit_ms=args.ttft, e2e_limit_ms=args.e2e, python=platform.python_version())
    data = dict(config=config, trials=[], summary={})
    print("trial policy    done 429 pass queue95_ms service95_ms first95_ms e2e95_ms good/s")
    for trial in range(args.repeats):
        plan = traffic(trial)
        order = [None, args.waiting] if trial % 2 == 0 else [args.waiting, None]
        for waiting in order:
            policy = "unlimited" if waiting is None else "bounded"
            await run(WARMUP, waiting, args, warm=True)
            trial_data = await run(plan, waiting, args)
            data["trials"].append(dict(trial=trial, policy=policy, **trial_data))
            s = trial_data["stats"]["all"]
            print(f"{trial:5} {policy:9} {s['completed']:4} {s['rejected']:3} {s['passed']:4}",
                  *(f"{s[key]:10.2f}" for key in ("queue_p95_ms", "service_p95_ms",
                                                 "ttft_p95_ms", "e2e_p95_ms", "goodput_rps")))
    for policy in ("unlimited", "bounded"):
        runs = [x for x in data["trials"] if x["policy"] == policy]
        rates = [x["stats"]["all"]["goodput_rps"] for x in runs]
        data["summary"][policy] = dict(median_goodput=statistics.median(rates),
                                       min_goodput=min(rates), max_goodput=max(rates))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--waiting", type=int, default=2, help="waiting places in bounded policy")
    parser.add_argument("--ttft", type=float, default=75, help="first chunk SLO in ms")
    parser.add_argument("--e2e", type=float, default=145, help="completion SLO in ms")
    parser.add_argument("--json", type=Path, help="new file for actual measurements")
    args = parser.parse_args()
    if args.repeats < 1 or args.waiting < 0 or not all(math.isfinite(x) and x > 0
                                                     for x in [args.ttft, args.e2e]):
        parser.error("need positive repeats and deadlines, nonnegative waiting")
    if args.json and args.json.exists():
        parser.error("choose a new output file")
    data = asyncio.run(experiment(args))
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
