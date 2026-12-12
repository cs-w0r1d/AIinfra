"""Capture a controlled CPU trace or plot two host scopes from a Kineto JSON.

python gpu_labs/kineto.py capture /tmp/steps.json --delay-ms 4
python gpu_labs/kineto.py render /tmp/steps.json /tmp/steps.svg
Only capture needs PyTorch. The SVG excludes raw names, arguments and identifiers.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time


def capture(path, delay_ms):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    if not torch.autograd.kineto_available():
        raise RuntimeError("This PyTorch build lacks Kineto")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = torch.nn.Linear(512, 512)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = torch.randn(256, 512)

    def step(pause):
        with record_function("train_step"):
            with record_function("data"):
                if pause:
                    time.sleep(pause / 1000)
                x = batch.clone()
            with record_function("forward"):
                loss = model(x).square().mean()
            with record_function("backward"):
                loss.backward()
            with record_function("optimizer"):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

    for _ in range(3):
        step(0)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for pause in (0, delay_ms):
            step(pause)
            prof.step()
    prof.export_chrome_trace(str(path))
    print(f"torch={torch.__version__}  device=cpu  requested_wait_ms=[0, {delay_ms:g}]")


# Use fixed output labels, including for custom scopes. Never copy a file path,
# a user annotation or even an arbitrary operator name into a published chart.
PHASES = {"data": "#ffcc93", "forward": "#9ee2cc", "backward": "#b4cef7", "optimizer": "#e4caf7"}
OPS = set("aten::linear aten::addmm aten::mm aten::matmul aten::clone aten::copy_ aten::mean "
          "aten::square aten::pow aten::gelu aten::sum aten::add_ aten::mul aten::mul_".split())


def label(name):
    if name in PHASES or name in OPS:
        return name
    if name.startswith("FSDP::"):
        return "FSDP"
    if name.startswith("Optimizer."):
        return "optim"
    if name.startswith("autograd::") or name.endswith("Backward0"):
        return "autograd"
    return "op"


@dataclass(frozen=True)
class Span:
    name: str
    start: float  # microseconds from this scope's start
    duration: float
    depth: int


def host_steps(events, scope="train_step"):
    """Return up to two scope trees. A partial overlap is not a call stack."""
    rows = []
    for e in events:
        if e.get("ph") != "X" or e.get("cat") not in ("user_annotation", "cpu_op"):
            continue
        ts, dur = e.get("ts"), e.get("dur")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (ts, dur)):
            raise ValueError("invalid host timestamp or duration")
        if dur > 0:
            rows.append(e)
    rows.sort(key=lambda e: (e["ts"], -e["dur"]))
    roots = [e for e in rows if e["cat"] == "user_annotation" and e["name"] == scope]
    if not roots:
        raise ValueError("no complete host annotation found, check --scope")
    steps = []
    for root in roots[:2]:
        spans = [Span("step", 0, root["dur"], 0)]
        stack = [root["dur"]]
        for e in rows:
            if e is root or (root["pid"], root["tid"]) != (e["pid"], e["tid"]):
                continue
            start = e["ts"] - root["ts"]
            end = start + e["dur"]
            if start < 0 or end > root["dur"]:
                continue
            while len(stack) > 1 and start >= stack[-1]:
                stack.pop()
            if end > stack[-1]:
                raise ValueError("overlapping host ranges cannot be drawn as nested calls")
            spans.append(Span(label(e["name"]), start, e["dur"], len(stack)))
            stack.append(end)
        steps.append(spans)
    return steps


def render(steps):
    """Two time-aligned flame charts, retaining the same time scale."""
    height = 235 + len(steps) * 258
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}" '
           f'viewBox="0 0 1280 {height}" role="img" aria-labelledby="title desc">',
           '<title id="title">Kineto · CPU 火焰时间图</title>',
           '<desc id="desc">每步从零开始，横向按经过的时间对齐，向下展开同一线程的调用。仅展示前五层。</desc>',
           '<g font-family="Arial, Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def text(x, y, message, size=20, color="#153543", weight=500, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{message}</text>')

    def rect(x, y, width, h, color, radius=0):
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="{h}" '
                   f'fill="{color}" rx="{radius}"/>')

    rect(0, 0, 1280, height, "#f8fbfa")
    rect(0, 0, 1280, 118, "#0c373f")
    text(44, 48, "Kineto   /   CPU 火焰时间图", 34, "#ffffff", 700)
    text(44, 91, "横轴是每步开始后经过的时间，向下展开同一线程的调用。父层时间已经包含子层。", 23, "#b6eede")
    text(1232, 49, "PyTorch Profiler", 24, "#b6eede", 700, "end")
    total = max(step[0].duration for step in steps)
    scale = 1080 / total
    for tick in range(6):
        x = 144 + tick * 216
        rect(x, 176, 1, height - 260, "#cee2e2")
        text(x, 159, f"{total * tick / 5000:.2f}", 20, "#42616f", 500, "middle")
    text(44, 159, "毫秒", 20)
    for i, spans in enumerate(steps):
        y = 189 + i * 258
        text(44, y + 27, f"第 {i + 1} 步", 23, weight=700)
        for depth in range(1, 5):
            text(75, y + 26 + 38 * depth, f"L{depth}", 18, "#527180", anchor="middle")
        for span in spans:
            width = span.duration * scale
            if span.depth > 4 or width < 0.5:
                continue
            x = 144 + span.start * scale
            top = y + span.depth * 38
            color = PHASES.get(span.name, ("#295571", "#c5d8de", "#8cc1c1", "#c8e7e4", "#8cc1c1")[span.depth])
            svg.append(f'<g><title>{span.name} · {span.duration:.3f} µs</title>')
            rect(x, top, width - min(1, width * 0.1), 34, color, min(4, int(width / 4)))
            for name in (f"{span.name}  {span.duration / 1000:.2f} ms", span.name):
                if width > 16 + len(name) * 10:
                    text(round(x + 8, 2), top + 24, name, 18, "#ffffff" if not span.depth else "#153543", 600)
                    break
            svg.append("</g>")
        phases = [s for s in spans if s.depth == 1 and s.name in PHASES]
        if len(phases) <= 4:
            for n, phase in enumerate(phases):
                x = 144 + n * 270
                rect(x, y + 203, 17, 17, PHASES[phase.name], 4)
                text(x + 28, y + 219, f"{phase.name}   {phase.duration / 1000:.3f} ms", 20, weight=600)
    rect(44, height - 62, 1190, 1, "#cedfe3")
    text(44, height - 22, "仅画前五层、宽度至少 0.5 像素的事件。空白也可能是等待、未记录或被省略的操作。", 21, "#42616f")
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("capture", help="record two CPU steps with PyTorch")
    run.add_argument("trace", type=Path)
    run.add_argument("--delay-ms", type=float, default=4, help="sleep during the second data phase")
    plot = sub.add_parser("render", help="plot host events in a Kineto JSON without PyTorch")
    plot.add_argument("trace", type=Path)
    plot.add_argument("svg", type=Path)
    plot.add_argument("--scope", default="train_step", help="exact record_function label")
    args = parser.parse_args()
    try:
        if args.command == "capture":
            if not math.isfinite(args.delay_ms) or args.delay_ms < 0:
                parser.error("delay must be finite and nonnegative")
            capture(args.trace, args.delay_ms)
        else:
            if args.trace.resolve() == args.svg.resolve():
                parser.error("use a separate SVG output path")
            events = json.loads(args.trace.read_text(encoding="utf-8"))["traceEvents"]
            steps = host_steps(events, args.scope)
            for i, spans in enumerate(steps, 1):
                columns = [f"{s.name}={s.duration / 1000:.3f}" for s in spans if s.depth <= 1]
                print(f"#{i} host ms   " + "   ".join(columns))
            args.svg.write_text(render(steps), encoding="utf-8")
    except (KeyError, OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
