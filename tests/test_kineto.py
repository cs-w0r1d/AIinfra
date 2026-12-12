"""Synthetic traces for the standard-library Kineto reader. No GPU or torch needed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from gpu_labs.kineto import Span, host_steps, render


def event(name, ts, dur, **changes):
    return {"cat": "user_annotation", "ph": "X", "pid": 5, "tid": 7,
            "name": name, "ts": ts, "dur": dur, **changes}


class KinetoTest(unittest.TestCase):
    def test_sort_and_nest_selected_thread_only(self):
        events = [
            event("aten::mm", 105, 2, cat="cpu_op"),
            event("backward", 108, 1),
            event("forward", 102, 6),
            event("data", 100, 2),
            event("train_step", 100, 10),
            event("train_step", 100, 10, cat="gpu_user_annotation"),
            event("foreign", 102, 7, tid=8),
            event("foreign", 102, 7, pid=9),
            event("kernel", 103, 7, cat="kernel"),
            event("data", 103, 7, ph="B"),
            event("optim", 107, 0),
            event("outside", 99, 3),
            event("outside", 109, 3),
        ]
        self.assertEqual(host_steps(events), [[
            Span("step", 0, 10, 0),
            Span("data", 0, 2, 1),
            Span("forward", 2, 6, 1),
            Span("aten::mm", 5, 2, 2),
            Span("backward", 8, 1, 1),
        ]])

    def test_chronological_steps_use_shared_scale(self):
        events = [event("train_step", 48000, 1), event("train_step", 12000, 1000),
                  event("train_step", 32000, 2000)]
        svg = ET.fromstring(render(host_steps(events)))
        bars = [node.get("width") for node in svg.iter("{http://www.w3.org/2000/svg}rect")
                if node.get("fill") == "#295571"]
        self.assertEqual(bars, ["539.00", "1079.00"])

    def test_masks_names_paths_identifiers_and_arguments(self):
        events = [event("private-scope", 456123, 5, tid=628953),
                  event('/tmp/private<&>', 456124, 2, tid=628953, args={"data": "secret"})]
        svg = render(host_steps(events, "private-scope"))
        ET.fromstring(svg)
        for value in ("private", "secret", "/tmp", "628953", "456123"):
            self.assertNotIn(value, svg)

    def test_missing_corrupt_or_crossing_spans(self):
        for events in ([], [event("train_step", 0, float("nan"))],
                       [event("train_step", 0, 10), event("backward", 1, 5), event("optimizer", 4, 3)]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                host_steps(events)

    def test_render_cli_without_site_packages(self):
        script = Path(__file__).resolve().parents[1] / "gpu_labs" / "kineto.py"
        with tempfile.TemporaryDirectory() as directory:
            trace, svg = Path(directory) / "a.json", Path(directory) / "a.svg"
            trace.write_text(json.dumps({"traceEvents": [event("前向", 10, 1539)]}, ensure_ascii=False),
                             encoding="utf-8")
            command = [sys.executable, "-S", str(script), "render", str(trace), str(svg), "--scope", "前向"]
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertIn("step=1.539", result.stdout)
            ET.parse(svg)


if __name__ == "__main__":
    unittest.main()
