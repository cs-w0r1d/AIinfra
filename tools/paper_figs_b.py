"""Rebuild only the plates for papers 05, 06, 07, 09, 10 and 12."""

from importlib.util import module_from_spec, spec_from_file_location
from math import log10, sqrt
from pathlib import Path

if __package__:
    from .plates import Plate, read, ink, muted, teal, orange, blue, light, pale, mint, amber, white
else:
    from plates import Plate, read, ink, muted, teal, orange, blue, light, pale, mint, amber, white


def smooth():
    rows = read("paper05")["synthetic_w8a8"]
    keys = ["base", *sorted((k for k in rows["matched"] if k != "base"), key=float)]
    chosen = "0.5"
    p = Plate(15, "QUANTIZATION    /    SMOOTHQUANT", "尖峰换了通道，平滑还有效吗？",
              "合成线性层 · 静态 W8A8 · 纵轴是输出相对 L2 误差，越低越好 · 相邻水平线相差 10 倍")
    for x, color, label in [(50, teal, "尖峰与校准时一致"), (318, orange, "尖峰移至另一通道")]:
        p.dot(x + 9, 242, 8, color)
        p.text(x + 30, 250, label, 22, color, 700)
    p.text(1214, 250, "无变换单列，α = 0 仍会改变权重。", 21, muted, 500, "end")
    x = lambda i: 198 + i * 188
    y = lambda v: 297 - 104 * log10(v)
    p.box(x(keys.index(chosen)) - 76, 268, 152, 352, mint, 8)
    for v in (1, .1, .01):
        p.text(112, y(v) + 7, f"{v:g}", 21, muted, 500, "end")
        p.line(132, y(v), 1215, y(v))
    p.line((x(0) + x(1)) / 2, 276, (x(0) + x(1)) / 2, 610, muted, 1.5, "5 6")
    for i, key in enumerate(keys):
        p.text(x(i), 600, "无变换" if i == 0 else f"α = {float(key):g}", 22, ink, 700, "middle")
    for case, color in (("matched", teal), ("moved", orange)):
        values = [rows[case][k]["relative_l2"] for k in keys]
        for i in range(2, len(keys)):
            p.line(x(i - 1), y(values[i - 1]), x(i), y(values[i]), color, 3)
        for i, value in enumerate(values):
            below = (case == "matched") == (i > 0)
            p.dot(x(i), y(value), 8, color)
            offset = 49 if below and i == 0 else (34 if below else -15)
            p.text(x(i), y(value) + offset, f"{value:.4f}", 21, color, 700, "middle")
    moved = rows["moved"][chosen]
    ratio = moved["relative_l2"] / rows["moved"]["base"]["relative_l2"]
    p.footer(f"移位后，α = {chosen} 时有 {moved['overflow_fraction']:.2%} 的输入超界，输出相对误差约为无变换时的 {ratio:.1f} 倍。",
             "paper05.json")


def sampling():
    data = read("paper06")
    exact = {d["rho"]: d for d in data["exact"] if d["group_size"] == 16}
    base = exact[0]
    strata = base["strata"]
    p = Plate(16, "RL SYSTEMS    /    DAPO", "单条正确率没变，为什么采样成本翻倍？",
              f"合成概率模型 · 每题生成 {base['group_size']} 份回答 · 只保留有对有错的整组 · 目标为 {data['target']} 个保留组")
    p.text(50, 267, "01    过滤改变了题目构成", 24, ink, 700)
    p.text(650, 267, "02    组内共享抽样结果，保留率下降", 24, ink, 700)
    p.line(612, 244, 612, 614)
    colors = (blue, teal, orange)
    for i, (label, item) in enumerate(zip(("难", "中", "易"), strata)):
        x = 53 + i * 175
        p.box(x, 300, 19, 19, colors[i], 3)
        p.text(x + 29, 317, f"{label}  p={item['p']:g}", 20, muted, 600)
    for j, label in enumerate(("原始题库", "独立采样后保留的题目")):
        y = 380 + 119 * j
        p.text(52, y - 16, label, 21, ink, 600)
        start = 52
        for i, item in enumerate(strata):
            fraction = item["share_after"] if j else 1 / len(strata)
            width = 515 * fraction
            p.box(start, y, width - 2, 51, colors[i], 3)
            p.text(start + width / 2 - 1, y + 33, f"{fraction:.1%}", 18 if width < 80 else 22, white, 700, "middle")
            start += width
    p.text(51, 603, "p 表示该难度下单份回答的正确率。", 20, muted)
    for x, text, anchor in [(651, "共享概率", "start"), (824, "保留率", "middle"), (1217, "预计生成回答数", "end")]:
        p.text(x, 318, text, 21, muted, 600, anchor)
    maximum = max(row["expected_answers_to_target"] or 0 for row in exact.values())
    for j, rho in enumerate(sorted(exact)):
        row, y = exact[rho], 366 + 82 * j
        count = row["expected_answers_to_target"]
        color = (teal, orange, muted)[j]
        p.text(651, y + 8, f"ρ = {rho:g}", 22, ink, 700)
        p.text(824, y + 8, f"{row['keep']:.2%}", 22, color, 700, "middle")
        if count is not None:
            p.box(899, y - 13, 198, 26, pale, 4)
            p.box(899, y - 13, 198 * count / maximum, 26, color, 4)
            p.text(1217, y + 8, f"{count:,.0f}", 23, color, 700, "end")
        else:
            p.box(900, y - 21, 316, 42, pale, 6)
            p.text(1058, y + 8, "同组全对或全错，无法凑齐", 20, muted, 600, "middle")
    p.text(650, 603, "共享组只抽一次，其余组仍独立抽样。", 20, muted)
    p.footer("当一半的组共享抽样结果，保留率减半。固定保留组数时，预计回答数翻倍。", "paper06.json")


def reweight():
    data = read("paper07")["synthetic"]
    rows = {(v["train_label_noise_pct"], v["factor"]): v for v in data}
    factors = sorted({k[1] for k in rows})
    noises = sorted({k[0] for k in rows})
    seeds = len(data[0]["runs"])
    p = Plate(17, "ML SYSTEMS    /    JUST TRAIN TWICE", "把错例加权，最差组一定会改善吗？",
              f"合成分类实验 · 训练时给首轮错例加权 · 测试集四组等大，标签干净 · {seeds} 个种子取均值")
    p.line(638, 240, 638, 616)
    for j, noise in enumerate(noises):
        x = 51 + 608 * j
        sample = rows[noise, factors[0]]["runs"]
        fraction = sum(r["selected_minority"] for r in sample) / sum(r["selected"] for r in sample)
        p.text(x, 262, f"训练标签翻转概率  {noise}%", 24, ink, 700)
        p.text(x, 304, "权重", 20, muted, 600)
        for i, (color, label) in enumerate(((blue, "平均准确率"), (teal, "最差组准确率"))):
            pos = x + 108 + 202 * i
            p.box(pos, 287, 19, 19, color, 3)
            p.text(pos + 29, 304, label, 20, color, 700)
        for i, factor in enumerate(factors):
            row, y = rows[noise, factor], 348 + i * 89
            p.text(x + 63, y + 20, f"×{factor}", 23, ink, 700, "end")
            for k, (metric, color) in enumerate((("mean_avg", blue), ("mean_worst", teal))):
                f, yy = row[metric], y + k * 31
                p.box(x + 96, yy - 10, 346, 20, pale, 4)
                if f:
                    p.box(x + 96, yy - 10, 346 * f, 20, color, 4)
                else:
                    p.line(x + 96, yy - 10, x + 96, yy + 10, color, 3)
                p.text(x + 555, yy + 7, f"{f:.2%}", 21, color, 700, "end")
        p.text(x, 611, f"合并首轮错例后，少数组占 {fraction:.1%}。", 21, muted, 500)
    p.footer("标签含噪时，错例中会混入错标样本。即使最差组准确率相同，受影响的组也可能改变。", "paper07.json")


def offload():
    d = read("paper10")["synthetic"]
    cases = [v for v in d["cases"].values() if v["heads_per_order"] == 4]
    steps, window, launch, gbps = d["steps"], d["window_us"], d["launch_us"], d["GBps"]
    p = Plate(20, "CONDITIONAL MEMORY    /    ENGRAM", "平均搬运时间在窗口内，为什么仍要等？",
              f"合成查表流量 · 每阶 4 个哈希头 · {steps} 步 · 带宽 {gbps:g} GB/s · 单步启动 {launch:g} μs · 可重叠窗口 {window:g} μs")
    start, scale = 344, 22
    X = lambda us: start + us * scale
    p.text(50, 261, "表长起点与缓存行数", 22, ink, 700)
    p.text(1000, 261, "耗时 / μs", 21, ink, 700, "middle")
    p.text(1175, 261, "等待步数", 21, ink, 700, "middle")
    for i in (0, launch, 12, 18, window):
        p.text(X(i), 261, f"{i:g}", 20, orange if i == window else muted, 600, "middle")
        p.line(X(i), 280, X(i), 575)
    for i, row in enumerate(cases):
        y = 306 + 109 * i
        first, cache = row["moduli"][0], row["cache_slots"]
        p.text(51, y + 4, f"表长从 {first:,} 起", 21, ink, 700)
        p.text(51, y + 41, f"{cache:,} 行缓存" if cache else "无缓存", 21, muted)
        for j, value in enumerate((row["host_bytes"] / steps, row["peak_bytes_per_step"])):
            duration = launch + value / (1000 * gbps)
            yy = y + j * 37
            p.text(start - 26, yy + 7, "峰值" if j else "平均", 20, muted, 500, "end")
            p.box(start, yy - 12, scale * launch, 24, blue, 2)
            p.box(X(launch), yy - 12, scale * (min(duration, window) - launch), 24, teal, 2)
            if duration > window:
                p.box(X(window), yy - 12, scale * (duration - window), 24, orange, 2)
            p.text(1000, yy + 7, f"{duration:.2f}", 22, orange if duration > window else ink, 700, "middle")
        p.text(1175, y + 27, f"{row['stall_steps']} / {steps}", 24, orange if row["stall_steps"] else teal, 700, "middle")
    p.line(X(window), 275, X(window), 580, orange, 2, "5 4")
    for i, (color, label) in enumerate(((blue, "启动"), (teal, "窗口内搬运"), (orange, "超出窗口"))):
        x = 51 + i * 197
        p.box(x, 598, 19, 19, color, 3)
        p.text(x + 30, 615, label, 20, color, 700)
    p.text(1223, 615, "每步耗时 = 启动时间 + 本步缺失字节数 / 带宽", 21, muted, 500, "end")
    cached = cases[-1]
    p.footer(f"大表加入 {cached['cache_slots']:,} 行缓存后，仍有 {cached['stall_steps']} 步需要等待。完全隐藏搬运需约 "
             f"{cached['required_GBps_for_zero_stall']:.3f} GB/s。", "paper10.json")



def retention():
    data = read("paper09")
    # Regenerate the actual per-key probabilities with the experiment's own rules.
    source = Path(__file__).resolve().parents[1] / "labs" / "paper09.py"
    spec = spec_from_file_location("paper09", source)
    lab = module_from_spec(spec)
    spec.loader.exec_module(lab)
    recovered = {row["shift"]: row for row in data["rows"] if row["policy"] == "adaptive"}
    n = max(recovered[False]["kv_slots_128"])
    keys = [*range(10), *range(n - 4, n)]
    p = Plate(19, "KV CACHE    /    STREAMINGLLM + FASTGEN", "注意力从位置 0 移到 8，缓存还在吗？",
              f"合成注意力 · 序列长 {n} · 校准保留阈值 {data['tau']:.0%} · 各头固定策略 · 省略位置 10 至 {n - 5}")
    for x, c, label in [(49, teal, "保留"), (176, light, "丢弃")]:
        p.box(x, 232, 25, 25, c, 4)
        p.text(x + 36, 253, label, 21, ink, 600)
    p.dot(319, 245, 10, ink)
    p.text(341, 253, "圆点面积表示完整注意力中的权重", 21, ink, 600)
    p.dot(763, 245, 10, orange)
    p.text(784, 253, "漂移后的主要关注位置已丢弃", 21, orange, 600)
    X = lambda j: 257 + j * 48 + (55 if j >= 10 else 0)
    p.text(50, 302, "注意力头", 21, muted, 600)
    for i, k in enumerate(keys):
        p.text(X(i), 302, k, 20, orange if k == 8 else muted, 600, "middle")
    p.text(1045, 302, "保留槽数", 20, muted, 600, "middle")
    p.text(1179, 302, "保留权重", 20, muted, 600, "middle")
    labels = (("local", "局部头"), ("sink", "首位头"), ("broad", "均匀头"), ("sink", "首位头漂移后"))
    for i, (name, label) in enumerate(labels):
        drift = i == 3
        y = 347 + i * 72 + (17 if drift else 0)
        policy = data["selected"][name]
        probs = lab.attention(n, name, drift)
        keep = lab.indices(n, policy)
        mass, error = lab.measure(n, name, policy, drift)
        assert len(keep) == recovered[drift]["kv_slots_128"][lab.HEADS.index(name)]
        p.text(50, y + 8, label, 23, orange if drift else ink, 700)
        p.text((X(9) + X(10)) / 2, y + 7, "···", 24, muted, 700, "middle")
        for j, key in enumerate(keys):
            present = key in keep
            highlight = drift and key == max(range(n), key=probs.__getitem__)
            p.box(X(j) - 21, y - 24, 42, 48, amber if highlight else (teal if present else light), 5)
            p.dot(X(j), y, 17 * sqrt(float(probs[key])), orange if highlight else (white if present else ink))
        color = orange if drift else ink
        p.text(1045, y + 8, len(keep), 23, color, 700, "middle")
        p.text(1179, y + 8, f"{float(mass):.3%}", 22, color, 700, "middle")
    p.line(49, 534, 1223, 534)
    assert abs(recovered[True]["min_mass"] - float(mass)) < 1e-7
    p.footer(f"首位头仍保留位置 0 和最后 4 项。漂移后重新归一化，此时输出绝对误差为 {float(error):.6f}。",
             "paper09.json")


def adapters():
    data = read("paper12")["training"]
    runs = data["runs"]
    steps = sorted(runs["rank1"]["loss"], key=int)
    p = Plate(22, "FINE-TUNING    /    QLORA", "损失不再下降，是秩不够还是梯度为零？",
              f"合成线性层 · 冻结量化解码后的权重 · 目标增量秩为 4 · 学习率 {data['learning_rate']:g} · 短条长度表示损失")
    first = runs["rank1"]["loss"]["0"]
    floor = data["rank1_lower_bound"]
    p.text(49, 266, "更新矩阵 BA", 22, ink, 700)
    checkpoints = [363 + j * 190 for j in range(len(steps))]
    for x, step in zip(checkpoints, steps):
        p.text(x, 266, f"第 {step} 步", 22, muted, 600, "middle")
    for i, (key, color) in enumerate((("rank1", blue), ("rank4", teal), ("zero_init", orange))):
        row = runs[key]
        y = 310 + 99 * i
        p.text(50, y + 10, f"秩上限 {row['rank']}", 23, color, 700)
        p.text(50, y + 43, "A、B 都为零" if row["zero_both"] else "A 随机，B 为零", 20, muted)
        for x, step in zip(checkpoints, steps):
            loss = row["loss"][step]
            txt = f"{loss:.4f}" if loss >= .001 else f"{loss:.2e}".replace("e-0", "e-")
            p.text(x, y + 10, txt, 23, color, 700, "middle")
            p.box(x - 75, y + 25, 150, 17, pale, 3)
            p.box(x - 75, y + 25, 150 * loss / first, 17, color, 3)
            if key == "rank1":
                marker = x - 75 + 150 * floor / first
                p.line(marker, y + 20, marker, y + 47, ink, 3)
    p.line(59, 584, 59, 612, ink, 3)
    p.text(79, 606, f"黑线是秩 1 的理论下界 {floor:.2f}。三行的初始损失均为 {first:.2f}，横向按记录步数阅读。", 22, muted)
    p.footer("A 和 B 同时为零时，两个梯度也同时为零。即使秩上限足够，第一步也不会更新。", "paper12.json")


if __name__ == "__main__":
    for draw in (smooth, sampling, reweight, retention, offload, adapters):
        draw()
