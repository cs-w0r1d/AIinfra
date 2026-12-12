"""Run selected advanced labs serially in fresh processes. No dependency installation."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "offline": ("cluster", "canary", "gateway"),
    "torch": ("attention", "restart", "parity", "ptq"),
    "trace": ("routing",),
}
GROUPS["all"] = sum(GROUPS.values(), ())
THREADS = {key: "1" for key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
)}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def now():
    return datetime.now(timezone.utc).isoformat()


def run(name, out, args):
    script = ROOT / "labs" / f"{name}.py"
    target = out / f"{name}.json"
    log = out / f"{name}.log"
    cmd = [sys.executable, "-B", str(script), "--json", str(target)]
    record = {"name": name, "started_utc": now(), "command": cmd, "status": "failed",
              "exit_code": None, "inputs_sha256": {}, "log": log.name}
    start = time.perf_counter()
    try:
        inputs = [script]
        if name == "ptq" and args.wheel:
            cmd.extend(["--wheel", str(args.wheel)])
            inputs.append(args.wheel)
        if name == "routing":
            if not args.trace_dir:
                raise ValueError("routing needs --trace-dir with both FAST'25 traces")
            cmd.extend(["--trace-dir", str(args.trace_dir)])
            inputs.extend([ROOT / "labs/mooncake.py",
                           args.trace_dir / "conversation_trace.jsonl",
                           args.trace_dir / "toolagent_trace.jsonl"])
        for path in inputs:
            record["inputs_sha256"][str(path)] = sha(path)
        with log.open("xb") as stream:
            result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **THREADS},
                                    stdout=stream, stderr=subprocess.STDOUT)
        record["exit_code"] = result.returncode
        if result.returncode:
            raise ValueError(f"child exited with status {result.returncode}")
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, (dict, list)) or not data:
            raise ValueError("expected a nonempty JSON object or array")
        record.update(output=target.name, output_sha256=sha(target), status="passed")
    except (OSError, ValueError) as exc:
        record["error"] = str(exc)
        if not log.exists():
            log.write_text(str(exc) + "\n", encoding="utf-8")
    record.update(finished_utc=now(), elapsed_s=round(time.perf_counter() - start, 6))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--group", choices=GROUPS, default="offline")
    selection.add_argument("--labs", nargs="+", choices=GROUPS["all"], help="one or more lab names")
    parser.add_argument("--out", type=Path, help="new directory, default: unique temporary folder")
    parser.add_argument("--wheel", type=Path, help="local digits wheel for ptq, else ptq downloads it")
    parser.add_argument("--trace-dir", type=Path, help="FAST'25 input directory for routing")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with assertions enabled")
    names = list(dict.fromkeys(args.labs or GROUPS[args.group]))
    if args.trace_dir:
        args.trace_dir = args.trace_dir.resolve()
    if args.wheel:
        args.wheel = args.wheel.resolve()
    if args.out:
        out = args.out.resolve()
        if out.is_relative_to((ROOT / "results").resolve()):
            parser.error("--out must be outside the reference results directory")
        try:
            out.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            parser.error(str(error))
    else:
        out = Path(tempfile.mkdtemp(prefix="aiinfra-run-")).resolve()
    print(f"Reports: {out}", flush=True)
    report = {
        "started_utc": now(), "cwd": str(ROOT), "selected": names,
        "launcher": [sys.executable, *sys.argv], "runner_sha256": sha(Path(__file__)),
        "versions": {"python": platform.python_version(), "system": platform.system(),
                     "machine": platform.machine(), "torch": version("torch"), "numpy": version("numpy")},
        "thread_env": THREADS, "runs": [], "passed": [], "failed": [],
    }
    for name in names:
        print(f"Running {name}", flush=True)
        record = run(name, out, args)
        report["runs"].append(record)
        report[record["status"]].append(name)
        if name == names[-1]:
            report["finished_utc"] = now()
        pending = out / "manifest.tmp"
        pending.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        pending.replace(out / "manifest.json")
        print(f"{name}: {record['status']} ({record['elapsed_s']:.2f}s)", record.get("error", ""),
              flush=True)
        if record["status"] == "failed":
            print("  ", shlex.join(record["command"]), "log:", out / record["log"])
    print("Passed:", report["passed"], "Failed:", report["failed"])
    return int(bool(report["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
