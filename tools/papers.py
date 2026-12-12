"""Re-run offline paper labs and compare parsed JSON with the supplied reports.

python3 -B tools/papers.py
python3 -B tools/papers.py 04 06 --out /tmp/new-paper-reports
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
LESSONS = tuple(f"{n:02d}" for n in range(1, 13))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_report(path):
    def invalid_number(value):
        raise ValueError(f"non-finite number {value}")

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r}")
            obj[key] = value
        return obj

    try:
        # Compare numbers by decimal value, without confusing booleans with 0 or 1.
        report = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal,
                            parse_int=Decimal, parse_constant=invalid_number,
                            object_pairs_hook=unique)
        if not isinstance(report, (dict, list)) or not report:
            raise ValueError("expected a nonempty JSON object or array")
        return report
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def difference(expected, actual, at="$"):
    """Return the first structural or numerical discrepancy, ignoring object order."""
    if type(expected) is not type(actual):
        return f"{at}: expected {type(expected).__name__}, got {type(actual).__name__}"
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            return (f"{at}: missing {sorted(expected.keys() - actual.keys())}, "
                    f"extra {sorted(actual.keys() - expected.keys())}")
        children = ((k, expected[k], actual[k]) for k in expected)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{at}: expected length {len(expected)}, got {len(actual)}"
        children = ((i, a, b) for i, (a, b) in enumerate(zip(expected, actual)))
    else:
        if expected != actual:
            return f"{at}: expected {expected!r}, got {actual!r}"
        return None
    for key, a, b in children:
        issue = difference(a, b, f"{at}[{key!r}]")
        if issue is not None:
            return issue
    return None


def run(number, out):
    name = f"paper{number}"
    script = ROOT / "labs" / f"{name}.py"
    reference = ROOT / "results" / f"{name}.json"
    output = out / reference.name
    row = dict(name=name, status="failed", exit_code=None, script_sha256=None,
               reference_sha256=None, output_sha256=None)
    try:
        row["script_sha256"] = sha256(script)
        child = subprocess.run([sys.executable, "-B", "-S", str(script), "--json", str(output)],
                               cwd=ROOT, capture_output=True, timeout=120)
        row["exit_code"] = child.returncode
        if child.returncode:
            detail = (child.stderr or child.stdout).decode("utf-8", "replace").strip()
            raise RuntimeError(f"exit {child.returncode}: {detail[-1000:]}")
        row["output_sha256"] = sha256(output)
        row["reference_sha256"] = sha256(reference)
        issue = difference(parse_report(reference), parse_report(output))
        if issue:
            raise ValueError(issue)
        row["status"] = "passed"
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        row["error"] = str(error)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", nargs="*", metavar="NN", help="01 through 12, default all")
    parser.add_argument("--out", type=Path, help="new output directory, default a fresh temp directory")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.numbers or LESSONS))
    if any(n not in LESSONS for n in selected):
        parser.error("use two-digit paper numbers 01 through 12")
    try:
        if args.out is None:
            out = Path(tempfile.mkdtemp(prefix="aiinfra-papers-")).resolve()
        else:
            out = args.out.resolve()
            if out.is_relative_to((ROOT / "results").resolve()):
                parser.error("keep --out outside the reference results directory")
            out.mkdir(parents=True, exist_ok=False)
        print(f"Reports: {out}", flush=True)
        manifest = dict(python=platform.python_version(), selected=selected,
                        passed=[], failed=[], runs=[])
        for number in selected:
            row = run(number, out)
            manifest["runs"].append(row)
            manifest[row["status"]].append(row["name"])
            print(f"{row['name']} {row['status']}", row.get("error", ""), flush=True)
        with (out / "manifest.json").open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, ensure_ascii=False)
            file.write("\n")
    except OSError as error:
        parser.error(str(error))
    print(f"{len(manifest['passed'])} passed, {len(manifest['failed'])} failed")
    return int(bool(manifest["failed"]))


if __name__ == "__main__":
    sys.exit(main())
