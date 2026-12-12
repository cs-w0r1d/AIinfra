"""标准库检查 CLI 与计时口径。设置 AIINFRA_TEST_TRITON=1 再跑解释器与离线编译。"""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gpu_labs"))
import fp8_recipe
import triton_ops


class Hardware(unittest.TestCase):
    def test_help_without_site_packages(self):
        for name in ("triton_ops", "fp8_recipe"):
            out = subprocess.check_output(
                [sys.executable, "-BS", f"gpu_labs/{name}.py", "--help"], cwd=ROOT, text=True)
            self.assertIn("usage:", out)

    def test_bad_shape_dtype_and_environment(self):
        for flags in (["--tile", "192"], ["--tile", "0"], ["--cols", "16385"],
                      ["--rows", "0"], ["--iters", "-1"], ["--interpret", "--dtype", "bf16"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                triton_ops.parse_args(flags)
        with patch.dict(os.environ, TRITON_INTERPRET="1"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                triton_ops.parse_args([])
            args = triton_ops.parse_args(["--interpret", "--op", "softmax", "--cols", "65536"])
            self.assertEqual(args.rows, 5)

    def test_useful_bytes(self):
        self.assertEqual(triton_ops.logical_bytes("softmax", 3, 5, 2), 60)
        self.assertEqual(triton_ops.logical_bytes("rmsnorm", 3, 5, 2), 70)

    def test_matmul_shape_and_useful_work(self):
        self.assertEqual(triton_ops.parse_args(["--interpret"]).op, "both")
        flags = ["--op", "matmul", "--interpret"]
        args = triton_ops.parse_args(flags)
        self.assertEqual((args.rows, args.cols, args.k, args.block), (65, 67, 35, 64))
        self.assertEqual(triton_ops.matmul_work(3, 5, 7, 2), (210, 142))
        for bad in (flags + ["--k", "0"], flags + ["--block", "48"],
                    flags + ["--m", "65536", "--k", "65536"], ["--interpret", "--k", "2"]):
            with self.subTest(flags=bad), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                triton_ops.parse_args(bad)

    def test_batch_order_and_units_with_fake_events(self):
        # 固定每批耗时 4 ms，只查统计方法与调用顺序。
        calls = []
        event = Mock()
        event.elapsed_time.return_value = 4.0
        cuda = Mock()
        cuda.Event.return_value = event
        cuda.nvtx.range.return_value = nullcontext()
        options = SimpleNamespace(warmup=1, batches=2, iters=2)
        output = io.StringIO()
        with redirect_stdout(output):
            triton_ops.measure(SimpleNamespace(cuda=cuda), options, "softmax",
                               {"torch": lambda: calls.append("a"), "triton": lambda: calls.append("b")},
                               6_000_000)
        self.assertEqual("".join(calls), "ab" + "aabb" + "bbaa")
        cuda.synchronize.assert_called_once()
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r["impl"] for r in rows], ["torch", "triton"])
        for row in rows:
            self.assertEqual(row["samples_ms"], [2.0, 2.0])
            self.assertEqual(row["effective_GB_s"], 3.0)
        output = io.StringIO()
        with redirect_stdout(output):
            triton_ops.measure(SimpleNamespace(cuda=cuda), options, "matmul",
                               {"triton": lambda: None}, 3_000_000, 6_000_000_000)
        row = json.loads(output.getvalue())
        self.assertEqual(row["TFLOP_s"], 3.0)
        self.assertEqual(row["FLOP_per_byte"], 2000.0)

    def test_recipe_scope_and_unsupported_device(self):
        for flags in (["--recipe", "mx", "--hybrid"], ["--recipe", "block", "--history", "4"],
                      ["--history", "0"], ["--margin", "-1"], ["--steps", "2", "--spike-step", "3"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                fp8_recipe.parse_args(flags)
        checks = Mock()
        checks.check_fp8_block_scaling_support.return_value = False, "unsupported"
        args = fp8_recipe.parse_args(["--recipe", "block"])
        with self.assertRaisesRegex(SystemExit, "unsupported"):
            fp8_recipe.choose_recipe(args, None, checks)

    def test_delayed_history_is_explicit(self):
        args = fp8_recipe.parse_args(["--hybrid", "--history", "7", "--margin", "1"])
        checks, recipes = Mock(), Mock()
        checks.check_fp8_support.return_value = True, ""
        fp8_recipe.choose_recipe(args, recipes, checks)
        recipes.DelayedScaling.assert_called_once_with(fp8_format=recipes.Format.HYBRID, margin=1,
                                                       amax_history_len=7, amax_compute_algo="max")


if os.environ.get("AIINFRA_TEST_TRITON") == "1":
    class OptionalTriton(unittest.TestCase):
        def test_cpu_interpreter(self):
            # 解释器开关必须在导入 Triton 前设置，子进程与编译进程隔离。
            script = """
from gpu_labs.triton_ops import main
for dtype in ('fp16', 'fp32'):
    for cols in (1, 31, 32, 33, 255, 256, 257, 511, 513, 1024, 4097, 16384, 65536):
        op = 'softmax' if cols > 16384 else 'both'
        main(['--interpret', '--op', op, '--cols', str(cols), '--dtype', dtype])
    for m, n, k, block in ((1, 1, 1, 32), (64, 64, 32, 64), (65, 67, 35, 64), (129, 131, 67, 128)):
        main(['--interpret', '--op', 'matmul', '--m', str(m), '--n', str(n),
              '--k', str(k), '--block', str(block), '--dtype', dtype])
"""
            output = subprocess.check_output([sys.executable, "-B", "-c", script],
                                             cwd=ROOT, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
            rows = [json.loads(line) for line in output.splitlines()]
            verified = [r for r in rows if r["kind"] == "verified"]
            self.assertEqual(len(verified), 58)
            gemms = [r for r in verified if r["op"] == "matmul"]
            self.assertEqual(len(gemms), 8)
            self.assertEqual(gemms[2]["grid"], [2, 2])
            self.assertEqual(gemms[2]["flops"], 2 * 65 * 67 * 35)
            self.assertFalse(any(r["kind"] == "timing" for r in rows))

        def test_compile_cubin(self):
            import triton
            from triton.backends.compiler import GPUTarget
            from triton.compiler import ASTSource
            for op, fn in triton_ops.kernels().items():
                const = {"N": 4097, "BLOCK": 256}
                if op == "rmsnorm":
                    const.update(BLOCK=8192, EPSILON=triton_ops.EPS)
                elif op == "matmul":
                    const = {"M": 65, "N": 67, "K": 35, "BLOCK": 64, "BK": 32}
                for cc in (80, 90, 100):
                    for dtype in ("fp16", "bf16", "fp32"):
                        with self.subTest(op=op, cc=cc, dtype=dtype):
                            sig = {k: "constexpr" if k in const else "*" + dtype for k in fn.arg_names}
                            src = ASTSource(fn, signature=sig, constexprs=const)
                            compiled = triton.compile(src, target=GPUTarget("cuda", cc, 32),
                                                      options={"num_warps": 4})
                            self.assertTrue(compiled.asm["cubin"].startswith(b"\x7fELF"))


if __name__ == "__main__":
    unittest.main()
