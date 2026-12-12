"""单卡前向实验。用 --interpret 在 CPU 上运行同一份 Triton 源码，只核对数值。"""
import argparse
import json
import os
import statistics

EPS = 1e-5
# 对 FP32 参考值逐元素检查，接近零时由绝对误差兜底。
TOLERANCE = {"fp32": (3e-5, 2e-6), "fp16": (2e-3, 2e-6), "bf16": (1e-2, 2e-5)}


def kernels():
    # Triton 的 JIT 从函数的全局命名空间解析 tl。推迟导入让 --help 只需标准库。
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _rmsnorm(X, W, Y, N: tl.constexpr, BLOCK: tl.constexpr, EPSILON: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        valid = col < N
        offset = row * N + col
        x = tl.load(X + offset, mask=valid, other=0.0).to(tl.float32)
        w = tl.load(W + col, mask=valid, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPSILON)
        tl.store(Y + offset, x * inv_rms * w, mask=valid)

    @triton.jit
    def _online_softmax(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
        base = tl.program_id(0).to(tl.int64) * N
        lane = tl.arange(0, BLOCK)
        maximum = tl.full((), -float("inf"), tl.float32)
        total = tl.full((), 0.0, tl.float32)
        # 每一块至少有一个有效值。这里约定整行输入均为有限数。
        for start in range(0, N, BLOCK):
            col = start + lane
            x = tl.load(X + base + col, mask=col < N, other=-float("inf")).to(tl.float32)
            new_max = tl.maximum(maximum, tl.max(x, axis=0))
            total = total * tl.exp(maximum - new_max) + tl.sum(tl.exp(x - new_max), axis=0)
            maximum = new_max

        # 此处需要每个概率，拿到最终分母后再遍历一次。
        for start in range(0, N, BLOCK):
            col = start + lane
            x = tl.load(X + base + col, mask=col < N, other=-float("inf")).to(tl.float32)
            tl.store(Y + base + col, tl.exp(x - maximum) / total, mask=col < N)

    @triton.jit
    def _matmul(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                BLOCK: tl.constexpr, BK: tl.constexpr):
        # 二维网格的一个 program 独占输出的一块，沿 K 扫过所有部分积。
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for start in range(0, K, BK):
            k = start + tl.arange(0, BK)
            a = tl.load(A + row[:, None] * K + k[None, :],
                        mask=(row[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(B + k[:, None] * N + col[None, :],
                        mask=(k[:, None] < K) & (col[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(C + row[:, None] * N + col[None, :], acc,
                 mask=(row[:, None] < M) & (col[None, :] < N))

    return {"rmsnorm": _rmsnorm, "softmax": _online_softmax, "matmul": _matmul}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--op", choices=["rmsnorm", "softmax", "both", "matmul"], default="both",
                        help="both 只运行 RMSNorm 和 softmax。矩阵乘单独选 matmul")
    parser.add_argument("--interpret", action="store_true", help="CPU 解释执行，不计时")
    parser.add_argument("--rows", "--m", type=int, help="输出行数（matmul 默认 GPU 2048，解释器 65）")
    parser.add_argument("--cols", "--n", type=int, help="输出列数（matmul 默认 GPU 2048，解释器 67）")
    parser.add_argument("--k", type=int, help="矩阵乘公共维（GPU 2048，解释器 35）")
    parser.add_argument("--block", type=int, choices=[32, 64, 128], help="矩阵乘输出方块边长（默认 64）")
    parser.add_argument("--dtype", choices=TOLERANCE, default="fp16", help="输入与输出类型")
    parser.add_argument("--tile", type=int, default=256, help="softmax 列块宽度，32 到 4096 的 2 的幂")
    parser.add_argument("--warps", type=int, default=4, choices=[1, 2, 4, 8], help="每 program 的 warp 数")
    parser.add_argument("--warmup", type=int, default=10, help="每个实现预热次数")
    parser.add_argument("--batches", type=int, default=7, help="交错计时批数")
    parser.add_argument("--iters", type=int, default=25, help="每批重复次数")
    parser.add_argument("--seed", type=int, default=17, help="随机种子")
    args = parser.parse_args(argv)
    m, n = (5, 513) if args.interpret else (4096, 4097)
    if args.op == "matmul":
        m, n = (65, 67) if args.interpret else (2048, 2048)
        if args.k is None:
            args.k = 35 if args.interpret else 2048
        if args.block is None:
            args.block = 64
    elif args.k is not None or args.block is not None:
        parser.error("--k 与 --block 仅用于 --op matmul")
    if args.rows is None:
        args.rows = m
    if args.cols is None:
        args.cols = n
    if min(args.rows, args.cols, args.warmup, args.batches, args.iters) < 1:
        parser.error("矩阵各维、预热与计时次数必须为正")
    if not 32 <= args.tile <= 4096 or args.tile & (args.tile - 1):
        parser.error("--tile 必须是 32 到 4096 的 2 的幂")
    if args.op in ("rmsnorm", "both") and args.cols > 16384:
        parser.error("此 RMSNorm 示例只处理列数不超过 16384 的行，可单独选 --op softmax")
    if args.cols > 65536 or args.rows * args.cols > 2**27:
        parser.error("教学样本上限为 65536 列、总计 2^27 个元素")
    if args.op == "matmul" and (not 1 <= args.k <= 65536 or args.k * max(args.rows, args.cols) > 2**27):
        parser.error("矩阵乘要求 1 ≤ K ≤ 65536 且每个矩阵至多 2^27 个元素")
    if args.interpret and args.dtype == "bf16":
        parser.error("Triton 3.5 解释器对 BF16 支持有限，请选 fp16 或 fp32")
    if not args.interpret and os.environ.get("TRITON_INTERPRET", "0") != "0":
        parser.error("GPU 测量前请取消 TRITON_INTERPRET，或用 --interpret 只核对数值")
    return args


def logical_bytes(op, rows, cols, itemsize):
    """最低逻辑流量。RMSNorm 的共享权重在整次调用中只计一次。"""
    return (2 * rows * cols + (cols if op == "rmsnorm" else 0)) * itemsize


def matmul_work(m, n, k, itemsize):
    """按有效乘加和 A、B 各读一次、C 写一次计算，不计填充。"""
    return 2 * m * n * k, (m * k + k * n + m * n) * itemsize


def measure(torch, args, op, calls, nbytes, flops=None):
    for call in calls.values():
        for _ in range(args.warmup):
            call()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # 首次 record 才创建底层事件，移到计时循环之外。
    begin.record()
    end.record()
    end.synchronize()
    timings = {name: [] for name in calls}
    for i in range(args.batches):
        order = list(calls) if i % 2 == 0 else list(reversed(calls))
        for name in order:
            call = calls[name]
            with torch.cuda.nvtx.range(f"bench_{name}_{op}"):
                begin.record()
                for _ in range(args.iters):
                    call()
                end.record()
                end.synchronize()
            timings[name].append(begin.elapsed_time(end) / args.iters)

    for name, samples in timings.items():
        ms = statistics.median(samples)
        if ms <= 0:
            raise RuntimeError("计时分辨率不足，请增大 --iters 或矩阵形状")
        record = dict(kind="timing", op=op, impl=name, samples_ms=samples,
                      median_ms=ms, logical_bytes=nbytes, effective_GB_s=nbytes / (ms * 1e6))
        if flops is not None:
            record.update(TFLOP_s=flops / (ms * 1e9), FLOP_per_byte=flops / nbytes)
        print(json.dumps(record))


def run_matmul(torch, triton, args, kernel, device, dtype):
    m, n, k, block = args.rows, args.cols, args.k, args.block
    grid = (triton.cdiv(m, block), triton.cdiv(n, block))
    a = torch.randn((m, k), device=device, dtype=dtype)
    # 控制输出的典型量级，便于不同 K 沿用同一套误差阈值。
    b = torch.randn((k, n), device=device, dtype=dtype) / (k ** 0.5)
    if not args.interpret:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    def custom(check=False):
        out = a.new_empty((m, n))
        if check:
            out.fill_(float("nan"))
        kernel[grid](a, b, out, m, n, k, block, 32, num_warps=args.warps)
        return out

    def native():
        return torch.matmul(a, b)

    ref = torch.matmul(a.float(), b.float())
    errors = {}
    for name, value in (("triton", custom(check=True)), ("torch", native())):
        torch.testing.assert_close(value.float(), ref, rtol=TOLERANCE[args.dtype][0], atol=5e-5)
        errors[name] = (value.float() - ref).abs().amax().item()
    flops, nbytes = matmul_work(m, n, k, a.element_size())
    print(json.dumps(dict(kind="verified", op="matmul", grid=grid, tile=[block, block, 32],
                          random_max_abs=errors, flops=flops, logical_bytes=nbytes,
                          FLOP_per_byte=flops / nbytes)))
    if not args.interpret:
        measure(torch, args, "matmul", {"torch": native, "triton": custom}, nbytes, flops)


def run(torch, triton, args, op, kernel, x, weight):
    rows, cols = x.shape
    block = triton.next_power_of_2(cols) if op == "rmsnorm" else args.tile

    def custom(inp=x, check=False):
        out = torch.empty_like(inp)
        if check:
            out.fill_(float("nan"))  # 漏写一个元素也要被发现
        grid = (inp.shape[0],)
        if op == "rmsnorm":
            kernel[grid](inp, weight, out, cols, block, EPS, num_warps=args.warps)
        else:
            kernel[grid](inp, out, cols, block, num_warps=args.warps)
        return out

    def native(inp=x):
        if op == "rmsnorm":
            return torch.nn.functional.rms_norm(inp, (cols,), weight, eps=EPS)
        return torch.softmax(inp, dim=-1)

    def verify(inp):
        fp = inp.float()
        if op == "rmsnorm":
            ref = fp * torch.rsqrt(fp.square().mean(dim=1, keepdim=True) + EPS) * weight.float()
        else:
            ref = torch.softmax(fp, dim=-1)
        rtol, atol = TOLERANCE[args.dtype]
        errors = {}
        for name, output in (("triton", custom(inp, check=True)), ("torch", native(inp))):
            if output.dtype != inp.dtype:
                raise AssertionError(f"{name} 输出类型不符合约定")
            value = output.float()
            torch.testing.assert_close(value, ref, rtol=rtol, atol=atol)
            errors[name] = (value - ref).abs().amax().item()
            if op == "softmax":
                sums = value.sum(dim=1)
                torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=rtol)
        return errors

    # 零行、整行相同的负数和最后一列刷新最大值，单独测，避免混入计时。
    edge = x.new_zeros((3, cols))
    edge[1].fill_(-100)
    edge[2, 0], edge[2, -1] = 99, 100
    print(json.dumps(dict(kind="verified", op=op, block=block,
                          edge_max_abs=verify(edge), random_max_abs=verify(x))))
    if not args.interpret:
        measure(torch, args, op, {"torch": native, "triton": custom},
                logical_bytes(op, rows, cols, x.element_size()))


def main(argv=None):
    args = parse_args(argv)
    if args.interpret:
        os.environ["TRITON_INTERPRET"] = "1"
    try:
        import torch
        import triton
    except ImportError as exc:
        raise SystemExit(f"本实验需要 PyTorch 和 Triton，安装步骤见 docs/hardware.md。{exc}") from exc

    device = "cpu" if args.interpret else "cuda"
    if not args.interpret and (not torch.cuda.is_available() or not torch.version.cuda):
        raise SystemExit("未检测到 CUDA 设备。用 --interpret 进行 CPU 数值检查。")
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("该设备不支持原生 BF16，请选 fp16 或 fp32")
    print(json.dumps(dict(kind="config", **vars(args), torch=torch.__version__, triton=triton.__version__,
                          cuda=torch.version.cuda, device="cpu" if args.interpret else torch.cuda.get_device_name(),
                          cc=None if args.interpret else torch.cuda.get_device_capability())))
    torch.manual_seed(args.seed)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    ops = kernels()
    if args.op == "matmul":
        return run_matmul(torch, triton, args, ops["matmul"], device, dtype)
    x = torch.randn((args.rows, args.cols), device=device, dtype=dtype)
    weight = torch.randn(args.cols, device=device, dtype=dtype)
    for op in ("rmsnorm", "softmax"):
        if args.op in (op, "both"):
            run(torch, triton, args, op, ops[op], x, weight)


if __name__ == "__main__":
    main()
