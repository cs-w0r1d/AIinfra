"""Draw the Mooncake bandwidth threshold and DuQuant timing plates."""
from math import ceil
from plates import Plate, amber, blue, ink, light, mint, muted, orange, pale, read, teal, white


def bandwidth():
    data = read("paper08")
    rows = data["workloads"]["conversation"]["sweep"]
    setup, local = data["fixed_ms"], data["local_ms_per_block"]
    mib = round(rows[0]["ms_per_block"] * rows[0]["gbps"] * 1e6 / 8 / 2**20)
    pivot = next(r for r in rows if r["gbps"] == 100)
    n = pivot["min_blocks"]
    p = Plate(18, "PAPER 08    /    MOONCAKE", "远程命中多少块，才比本地重算快？",
              f"课堂成本模型 · 每块 {mib} MiB · 每次远取启动 {setup:g} ms · 本地重算 {local:g} ms / 块 · 不考虑传输与计算重叠")
    p.text(49, 256, "远取节省的时间  /  毫秒", 25, ink, 700)
    for x, col, bg, label in [(732, orange, amber, "负数 · 本地更快"), (1004, teal, mint, "正数 · 远取更快")]:
        p.box(x, 232, 26, 26, bg, 5)
        p.dot(x+13, 245, 5, col)
        p.text(x+40, 253, label, 21, col, 700)
    counts = [1, 2, 4, n-1, n, 2*n]
    p.text(51, 306, "带宽", 21, muted, 600)
    p.text(1159, 306, "远取门槛", 21, muted, 600, "middle")
    for j, k in enumerate(counts):
        p.text(264+j*143, 306, f"{k} 块", 21, muted, 600, "middle")
    p.line(1071, 286, 1071, 574, light, 2)
    for i, row in enumerate(rows):
        y = 324+i*64
        threshold = row["min_blocks"]
        p.text(49, y+36, f"{row['gbps']} Gbps", 23, ink, 700)
        p.text(1159, y+36, "无解" if threshold is None else f"{threshold} 块起", 22,
               orange if threshold is None else teal, 700, "middle")
        for j, k in enumerate(counts):
            x = 264+j*143
            saving = k * (local-row["ms_per_block"]) - setup
            assert (saving > 0) == (threshold is not None and k >= threshold)
            p.box(x-68, y, 136, 54, teal if k == threshold else (mint if saving > 0 else amber), 7)
            p.text(x, y+36, f"{saving:+.2f}".replace("-", "−"), 23,
                   white if k == threshold else (teal if saving > 0 else orange), 700, "middle")
    p.text(50, 617, f"节省时间 = 块数 ×（本地每块耗时 − 远程每块传输耗时）− {setup:g} ms。深绿色标出首次划算的块数。", 22, muted)
    p.footer(f"{pivot['gbps']} Gbps 时每块只省 {local-pivot['ms_per_block']:.3f} ms，需 {n} 块才抵消启动成本。"
             f"{rows[0]['gbps']} Gbps 时，单块传输已比重算慢。", "paper08.json")


def duquant():
    d = read("paper11")["devices"]
    p = Plate(21, "PAPER 11    /    DUQUANT", "模型生成更快，单层选错分块仍会变慢",
              "作者 2026 年 Ampere 记录 · 左侧为 LLaMA-2-7B 单卡生成，右侧为随机输入的单层配置扫描")
    p.line(643, 245, 643, 614, light, 2)
    p.text(49, 263, "01    每个解码步  /  毫秒", 24, ink, 700)
    p.text(685, 263, "02    A100 单层前向  /  微秒", 24, ink, 700)
    p.text(50, 307, "批量 1 · 输入 1,024 · 生成 32 · 解码 31 步", 21, muted)
    layer = d["a100"]["linear"][0]
    m, k, out = layer["mkn"]
    p.text(686, 307, f"投影形状    M = {m}     K = {k}     N = {out}", 21, muted)
    max_time = max(r["fp16_decode_per_token_ms"] for r in d.values())
    for i, name in enumerate(("a100", "a40")):
        row = d[name]
        y = 349+134*i
        p.text(51, y+29, name.upper(), 26, ink, 700)
        for j, (key, label, color) in enumerate((("fp16", "FP16", blue), ("rtn", "INT4", teal))):
            t = row[key+"_decode_per_token_ms"]
            yy = y+j*43
            p.text(208, yy+20, label, 20, color, 700, "end")
            p.box(225, yy, 295, 25, pale, 4)
            p.box(225, yy, 295*t/max_time, 25, color, 4)
            p.text(600, yy+21, f"{t:.2f}", 22, color, 700, "end")
    p.text(51, 608, f"端到端加速比    A100  {d['a100']['speedup']:.2f}×       A40  {d['a40']['speedup']:.2f}×", 22, ink, 700)
    longest = max(layer[k] for k in ("fp16_us", "tile4_us", "best_us"))
    for i, (key, label, color) in enumerate((("fp16_us", "FP16", blue),
                                            ("tile4_us", "INT4 配置 4", orange),
                                            ("best_us", "INT4 最快", teal))):
        t = layer[key]
        yy = 353+i*75
        p.text(686, yy+23, label, 22, color, 700)
        p.box(836, yy, 310, 29, pale, 5)
        p.box(836, yy, 310*t/longest, 29, color, 5)
        p.text(1232, yy+23, f"{t:.2f}", 22, color, 700, "end")
    p.text(686, 608, f"固定配置 4 比 FP16 多耗时 {100*(layer['tile4_us']/layer['fp16_us']-1):.1f}%。", 22, orange, 700)
    large = d["a100"]["linear"][-1]
    cut = ceil(d["a100"]["tile4_break_even_small_calls_per_large"])
    p.footer(f"配置 4 跑一次 M={large['mkn'][0]} 的大矩阵省 {large['fp16_us']-large['tile4_us']:,.0f} 微秒。再跑 {cut} 次右图的小矩阵，总耗时超过 FP16。",
             "paper11.json")


if __name__ == "__main__":
    bandwidth()
    duquant()
