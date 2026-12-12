"""单卡 Transformer Engine 2.8 实验。让两份同初始化的小 MLP 各自训练并比较 BF16 与 FP8。"""
import argparse
import json
import math
import os
from importlib.metadata import version


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--recipe", choices=["delayed", "current", "block", "mx"], default="delayed",
                        help="张量延迟、张量当前、Hopper 块缩放或 Blackwell MXFP8")
    parser.add_argument("--hybrid", action="store_true", help="让张量级配方在反向使用 E5M2")
    parser.add_argument("--history", type=int, help="仅 delayed，amax 取前几步的最大值（默认 4）")
    parser.add_argument("--margin", type=int, help="仅 delayed，额外预留的指数位移（默认 0）")
    parser.add_argument("--steps", type=int, default=12, help="每个模型训练多少步")
    parser.add_argument("--spike-step", type=int, default=0, help="第几步将输入左上角替换为 128，0 表示禁用")
    parser.add_argument("--seed", type=int, default=23, help="初始化和合成数据种子")
    args = parser.parse_args(argv)
    if args.steps <= 0 or not 0 <= args.spike_step <= args.steps:
        parser.error("--steps 需为正，--spike-step 需在 0 到步数之间")
    if args.recipe == "delayed":
        args.history = 4 if args.history is None else args.history
        args.margin = 0 if args.margin is None else args.margin
        if not 1 <= args.history <= 1024 or not 0 <= args.margin <= 8:
            parser.error("本实验 --history 取 1 至 1024，--margin 取 0 至 8")
    elif args.history is not None or args.margin is not None:
        parser.error("--history 与 --margin 仅用于 delayed 对照")
    if args.hybrid and args.recipe in ("mx", "block"):
        parser.error("本实验的块缩放组固定用 E4M3")
    return args


def choose_recipe(args, recipe, fp8):
    check = {"delayed": fp8.check_fp8_support, "current": fp8.check_fp8_support,
             "block": fp8.check_fp8_block_scaling_support, "mx": fp8.check_mxfp8_support}
    supported, reason = check[args.recipe]()
    if not supported:
        raise SystemExit(f"{args.recipe} 在当前环境不可用。{reason}")
    fmt = recipe.Format.HYBRID if args.hybrid else recipe.Format.E4M3
    if args.recipe == "delayed":
        return recipe.DelayedScaling(fp8_format=fmt, margin=args.margin,
                                     amax_history_len=args.history, amax_compute_algo="max")
    if args.recipe == "current":
        return recipe.Float8CurrentScaling(fp8_format=fmt)
    if args.recipe == "block":
        return recipe.Float8BlockScaling(fp8_format=fmt)
    return recipe.MXFP8BlockScaling(fp8_format=fmt)


def main(argv=None):
    args = parse_args(argv)
    try:
        import torch
        if not torch.cuda.is_available() or not torch.version.cuda:
            raise SystemExit("此训练实验需要 CUDA GPU。环境要求见 docs/hardware.md。")
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe
        from transformer_engine.pytorch import fp8
        import transformer_engine_torch as tex
    except (ImportError, OSError) as exc:
        raise SystemExit(f"请检查 PyTorch、TE 2.8 的扩展和 CUDA 依赖，见 docs/hardware.md。{exc}") from exc

    te_version = version("transformer_engine")
    if not te_version.startswith("2.8."):
        raise SystemExit(f"当前 TE 是 {te_version}，本实验使用 TE 2.8 的配方 API 和内部 scale 字段")
    policy = choose_recipe(args, recipe, fp8)
    print(json.dumps(dict(kind="config", **vars(args), te=te_version, torch=torch.__version__,
                          cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                          cc=torch.cuda.get_device_capability(), policy=repr(policy),
                          scale_env={k: os.getenv(k) for k in ("NVTE_FP8_BLOCK_SCALING_FP32_SCALES",
                                                               "NVTE_FP8_CURRENT_SCALING_POWER_2_SCALES")})))
    torch.manual_seed(args.seed)
    width = 256

    def model():
        def linear():
            return te.Linear(width, width, bias=False, device="cuda", params_dtype=torch.float32)
        return torch.nn.Sequential(linear(), torch.nn.GELU(), linear())

    base, low = model(), model()
    with torch.no_grad():
        for dest, source in zip(low.parameters(), base.parameters(), strict=True):
            dest.copy_(source)
    optimizers = [torch.optim.AdamW(net.parameters(), lr=1e-3) for net in (base, low)]
    normal = torch.randn((256, width), device="cuda", dtype=torch.bfloat16)

    def train_step(net, opt, x, target, enabled):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16), te.fp8_autocast(
                enabled=enabled, fp8_recipe=policy if enabled else None):
            y = net(x)
        # 梯度量级随 loss 的归约方式变化。这里对样本求均值、对通道求和。
        loss = (y.float() - target).square().sum(dim=1).mean()
        loss.backward()
        grad = torch.cat([p.grad.detach().flatten().float() for p in net.parameters()])
        if not torch.isfinite(loss).item() or not torch.isfinite(grad).all().item():
            raise FloatingPointError(f"step={step} fp8={enabled} 损失或梯度非有限")
        opt.step()
        return loss.item(), grad

    for step in range(1, args.steps + 1):
        x = normal.clone()
        if step == args.spike_step:
            x[0, 0] = 128
        target = x.float().sin()
        metrics = {"kind": "step", "step": step, "input_amax": x.abs().max().item()}
        if args.recipe == "delayed":
            # TE v2.8 的私有状态。先取快照，避免退出 autocast 后读到下一步的 scale。
            state = low[0].fp8_meta.get("scaling_fwd")
            index = int(tex.FP8FwdTensors.GEMM1_INPUT)
            scale = 1.0 if state is None else state.scale[index].item()
            metrics.update(input_scale=scale, input_over_range=int((x.float().abs() * scale > 448).sum()))
        loss_ref, g_ref = train_step(base, optimizers[0], x, target, False)
        loss_low, g_low = train_step(low, optimizers[1], x, target, True)
        norm_ref, norm_low = g_ref.norm().item(), g_low.norm().item()
        if not math.isfinite(norm_ref + norm_low) or min(norm_ref, norm_low) <= 0:
            raise FloatingPointError(f"step={step} 梯度范数异常，BF16={norm_ref} FP8={norm_low}")
        metrics.update(bf16_loss=loss_ref, fp8_loss=loss_low, bf16_grad_norm=norm_ref,
                       fp8_grad_norm=norm_low, grad_cos=torch.nn.functional.cosine_similarity(
                           g_ref, g_low, dim=0).item())
        print(json.dumps(metrics, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
