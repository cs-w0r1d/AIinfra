"""Rebuild paper lessons 1–4 figures from the reference JSON, without running labs."""
from fractions import Fraction

from plates import Plate, amber, blue, ink, light, mint, muted, orange, pale, read, sky, teal, white


def legend(p, x, y, label, color):
    p.box(x, y-17, 19, 19, color, 4)
    p.text(x+30, y, label, 21, ink, 600)


def flash_budget():
    data = read("paper01")
    single, pair = data["table3"]
    counter = data["counterfactual"]
    variant = counter["exchange_variant"]
    p = Plate(11, "PAPER 01    /    FLASHATTENTION-4", "两块协作省下的周期，够付交换成本吗？",
              "FA4 表 3 · 反向传播共享内存预算 · 前两行取自论文，末行只改变交换成本 · 单位为周期")
    parts = [("operands", "矩阵操作数", blue), ("dS_write", "写 dS", muted),
             ("dQ_read_write", "读写 dQ", teal), ("dS_exchange", "跨块交换 dS", orange)]
    for x, (_, label, color) in zip((214, 438, 606, 805), parts):
        legend(p, x, 258, label, color)
    p.text(1215, 258, "总周期", 22, ink, 700, "end")
    scale = 878 / variant["smem_total"]
    x0 = 214
    for i, (row, name, note) in enumerate(((single, "单块", "基线"), (pair, "双块", "原表"),
                                           (variant, "双块", "假设"))):
        y = 292 + i * 89
        p.text(49, y+37, name, 25, ink, 700)
        p.text(116, y+36, note, 21, muted)
        x = x0
        for key, _, color in parts:
            value = row["smem_terms"][key]
            if value:
                width = value * scale
                p.box(x, y, width-2, 56, color, 5)
                p.text(x + width/2 - 1, y+36, value, 22, white, 700, "middle")
                x += width
        p.text(1215, y+37, row["smem_total"], 27, (ink, teal, orange)[i], 700, "end")
    total = single["smem_total"]
    p.box(46, 556, 1188, 67, pale)
    p.text(68, 598, f'打平条件    交换成本 = {total} − {total-counter["exchange_tie"]} = {counter["exchange_tie"]} 周期', 23, ink, 700)
    p.text(749, 598, f'原表省 {total-pair["smem_total"]} 周期', 23, teal, 700)
    p.text(990, 598, f'假设多 {variant["smem_total"]-total} 周期', 23, orange, 700)
    p.footer("先合计同一资源的开销，再与矩阵乘和指数单元的预算取最大值。实际耗时还需上机测量。", "paper01.json")


def hot_expert():
    data = read("paper02")
    cfg = data["config"]
    n = cfg["devices"]
    a, b = data["hot"]["cap_8"], data["hot"]["cap_3"]
    p = Plate(12, "PAPER 02    /    EXPERT PARALLELISM", "派发量降了，最忙的卡却分到更多工作",
              f'合成热点路由 · {cfg["tokens_per_rank"]*n} 个 token 各选 {cfg["top_k"]} 个专家 · M 为每个 token 最多可去的设备数')
    p.text(48, 258, "每卡专家分配次数", 24, ink, 700)
    legend(p, 447, 258, "M = 8", blue)
    legend(p, 579, 258, "M = 3", orange)
    p.line(728, 247, 728, 615)
    bottom = 551
    scale = 224 / max(b["expert_assignments"])
    p.line(56, bottom, 698, bottom, light)
    for j in range(n):
        center = 92 + j*81
        p.text(center, bottom+31, j, 21, ink, 600, "middle")
        for off, case, color in ((-17, a, blue), (17, b, orange)):
            v = case["expert_assignments"][j]
            top = bottom - scale * v
            p.box(center+off-14, top, 28, bottom-top, color, 3)
            if j == 0:
                p.text(center+off, top-12, v, 21, color, 700, "middle")
    mean = sum(a["expert_assignments"]) / n
    level = bottom - scale * mean
    p.line(155, level, 694, level, muted, 2, "5 6")
    p.text(698, level-22, f"平均每卡 {mean:g} 次", 20, muted, 600, "end")
    p.text(377, 617, "设备编号", 20, muted, 400, "middle")
    for x, label, color in ((764, "统计口径", ink), (1035, "M = 8", blue), (1170, "M = 3", orange)):
        p.text(x, 258, label, 22, color, 700, "start" if x == 764 else "middle")
    rows = (("远程向量总数", lambda r: r["dispatch_vectors"]),
            ("单卡接收峰值", lambda r: max(r["recv"])),
            ("单卡分配峰值", lambda r: max(r["expert_assignments"])),
            ("分配峰均比", lambda r: f'{r["peak_over_mean"]:.3f}'))
    for i, (label, metric) in enumerate(rows):
        y = 318 + i*62
        p.text(764, y, label, 22, ink, 500)
        for x, case, color in ((1035, a, blue), (1170, b, orange)):
            p.text(x, y, metric(case), 24, color, 700, "middle")
        p.line(765, y+19, 1224, y+19)
    saved = 1-b["dispatch_vectors"]/a["dispatch_vectors"]
    extra = max(b["expert_assignments"])/max(a["expert_assignments"])-1
    for x, label, color, bg in ((755, f"派发少 {saved:.1%}", teal, mint), (995, f"峰值多 {extra:.1%}", orange, amber)):
        p.box(x, 550, 228, 58, bg)
        p.text(x+114, 587, label, 22, color, 700, "middle")
    p.footer("设备 0 上的专家 0 每次都入选。一个向量可在同卡交给多个专家，接收数相同也会有不同计算量。", "paper02.json")


def schedule():
    data = read("paper03")
    rounds = data["rounds"]
    best = max(rounds, key=lambda row: row["minimum_float"])
    count = best["rounds"]
    p = Plate(13, "PAPER 03    /    HETEROGENEOUS SCHEDULING",
              f"从 {count} 轮加到 {count+1} 轮，最小进度比为什么下降？",
              "Gavel 吞吐示例 · 本地穷举等长轮次 · 每轮两张卡运行不同作业，忽略切换成本")
    p.text(50, 253, "轮次", 22, muted, 600)
    for rank, name in enumerate(("V100", "K80")):
        p.text(49, 300+rank*57, name, 23, ink, 700)
    for i, pair in enumerate(best["schedule_V_K"]):
        x = 155 + i*97
        p.text(x+45, 253, i+1, 20, muted, 500, "middle")
        for j, job in enumerate(pair):
            p.box(x, 269+j*57, 91, 46, (blue, teal, orange)[job], 6)
            p.text(x+45, 300+j*57, f"作业 {job}", 20, white, 700, "middle")
    p.line(50, 395, 1224, 395)
    p.text(50, 439, "最优的最小进度比", 23, ink, 700)
    p.text(50, 486, "相对均分基线", 21, muted)
    p.text(50, 529, f'连续上界  {data["bound"]}', 21, teal, 700)
    p.text(50, 605, "总轮数", 21, muted, 600)
    base = 555
    upper = float(Fraction(data["bound"]))
    p.line(305, base, 1212, base, light, 2)
    p.line(305, 462, 1212, 462, teal, 2, "6 6")
    for j, row in enumerate(rounds[2:12]):
        x = 347+j*92
        y = base-93*(row["minimum_float"]-1)/(upper-1)
        color = teal if row == best else orange if row["rounds"] == count+1 else blue
        if y < base:
            p.line(x, base, x, y, color, 5)
        p.dot(x, y, 8, color)
        # Mask the upper-bound guide where it would cross a fraction.
        if y-38 < 462 < y-13:
            p.box(x-31, y-38, 62, 26, "#fafcfb", 0)
        p.text(x, y-18, row["minimum"], 21, color, 700, "middle")
        p.text(x, 605, row["rounds"], 21, ink, 600, "middle")
    p.footer(f'上方是 {count} 轮的最优排班。增加一轮后，整数轮次无法精确表示原有份额，平均进度比可能回落。', "paper03.json")


def speculative():
    rows = read("paper04")["sweep"]
    p = Plate(14, "PAPER 04    /    SPECULATIVE DECODING",
              f'同样的接受率，最佳草稿长度从 {rows[0]["best_k"]} 变成 {rows[-1]["best_k"]}',
              f'课堂成本模型 · 接受率 {rows[0]["alpha"]:.0%} · 每个草稿词成本 {rows[0]["c"]:.2f} · 单位为目标模型普通一步耗时')
    X = lambda k: 109+42*k
    Y = lambda s: 566-86*s
    p.text(49, 255, "预测加速倍数", 23, ink, 700)
    p.text(784, 255, "虚线为关闭投机时的基准", 20, muted, 400, "end")
    for v in range(4):
        p.line(X(0), Y(v), X(16), Y(v), muted if v==1 else light, 2, "6 6" if v==1 else "none")
        p.text(83, Y(v)+7, f"{v}×", 20, muted, 600, "end")
    for k in range(0, 17, 2):
        p.text(X(k), 596, k, 20, muted, 500, "middle")
    p.text(450, 627, "每轮提议的草稿词数 k", 20, muted, 600, "middle")
    p.line(823, 247, 823, 610)
    p.text(856, 255, "每个候选增加的验证成本", 23, ink, 700)
    for j, (case, color, bg) in enumerate(zip(rows, (teal, blue, orange), (mint, sky, amber))):
        values = case["speed_by_k"]
        for k, (left, right) in enumerate(zip(values, values[1:])):
            p.line(X(k), Y(left), X(k+1), Y(right), color, 4)
        for k, v in enumerate(values):
            p.dot(X(k), Y(v), 3.5, color)
        k, speed = case["best_k"], case["best_speed"]
        p.dot(X(k), Y(speed), 11, color)
        p.dot(X(k), Y(speed), 5, white)
        y = 280+j*113
        p.box(854, y, 367, 96, bg)
        p.box(854, y, 6, 96, color, 3)
        p.text(878, y+34, f'd = {case["extra"]:.2f}', 22, color, 700)
        p.text(878, y+74, f"最优 k = {k}", 23, ink, 700)
        p.text(1198, y+74, f"{speed:.3f}×", 25, color, 700, "end")
    p.footer("圆环标出各曲线的最高点。在这组模型参数下，验证成本最高的方案以关闭投机为最优。", "paper04.json")


if __name__ == "__main__":
    for draw in (flash_budget, hot_expert, schedule, speculative):
        draw()
