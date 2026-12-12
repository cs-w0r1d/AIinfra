"""Draw nine beginner diagrams with the same numbers as the course exercises."""
import math
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labs"))
import w01
import w02
import w03
import w04
import w05
import w06
import w07
import w08

INK = "#13343d"
TEAL, MINT, SEA = "#007568", "#d7efe5", "#0c514d"
FIRE, PEACH, ORANGE = "#a9491b", "#ffead6", "#ec843d"
MUTED, GRID, WHITE, PAPER = "#4e6468", "#d2dfdc", "#ffffff", "#fffbf1"


class Card:
    def __init__(self, week, topic, title, subtitle):
        self.key = f"{week:02}"
        index = [2, 4, 5, 6, 8, 9, 10, 11, 12][week]
        self.svg = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="840" viewBox="0 0 1080 840" role="img" aria-labelledby="t d">
<title id="t">{escape(title)}</title><desc id="d">{escape(subtitle)}</desc>
<defs>
<pattern id="hatch" width="13" height="13" patternUnits="userSpaceOnUse" patternTransform="rotate(38)">
<rect width="13" height="13" fill="#ffeddd"/><path d="M3 0V13" stroke="#f8b680" stroke-width="4"/></pattern>
</defs>
<g font-family="Arial,Noto Sans CJK SC,Microsoft YaHei,PingFang SC,sans-serif" fill="{INK}" stroke-linejoin="round">"""]
        self.box(0, 0, 1080, 840, PAPER, 0)
        self.box(42, 32, 12, 27, ORANGE, 3)
        self.text(68, 55, f"AI INFRA   /   图解 {index:02}   ·   {topic}", 28, TEAL, 700)
        self.text(1038, 55, "预备课" if not week else f"第 {week} 周", 28, MUTED, 600, "end")
        self.text(40, 126, title, 55, INK, 800)
        self.text(43, 180, subtitle, 31, MUTED)
        self.box(35, 210, 1010, 494, WHITE, 24, GRID)

    def text(self, x, y, message, size=32, color=INK, weight=500, anchor="start"):
        self.svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(message))}</text>')

    def center(self, x, y, message, size=32, color=INK, weight=600):
        self.text(x, y, message, size, color, weight, "middle")

    def box(self, x, y, w, h, fill, r=12, edge="none", stroke=2):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{edge}" stroke-width="{stroke}"/>')

    def label(self, x, y, w, h, message, bg, fg, size=32):
        self.box(x, y, w, h, bg, min(16, h/2))
        self.center(x+w/2, y+h/2+size*.35, message, size, fg, 700)

    def path(self, d, color, width=4, fill="none", dash="none"):
        self.svg.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-dasharray="{dash}"/>')

    def dot(self, x, y, r, fill, edge="none", width=2):
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{edge}" stroke-width="{width}"/>')

    def finish(self, message):
        self.box(35, 730, 1010, 80, SEA, 20)
        self.dot(86, 770, 23, "#ffca78")
        self.path("M76 770l7 7 14-16", SEA, 5)
        self.text(129, 782, message, 34, WHITE, 700)
        self.svg.append("</g></svg>\n")
        return "\n".join(self.svg)


def attention():
    p = Card(0, "注意力", "看哪里，和猜哪个词，是两次分配",
             "输入是「甲乙」。看最后一个位置，先读历史，再猜下一个词。")
    for j, (step, query, parts, labels, note) in enumerate([
        ("第一步", "看过的两个位置，各占多少？", [1, 2], ["位置 1", "位置 2"], "分数 0、ln 2，取指数后为 1 和 2"),
        ("第二步", "接下来写甲，还是写乙？", [1, math.e], ["词 甲", "词 乙"], "经过残差和前馈层，词表分数为 2/3 和 5/3"),
    ]):
        y = 237 + 235*j
        p.label(70, y, 146, 52, step, MINT if not j else PEACH, SEA if not j else FIRE, 29)
        p.text(239, y+38, query, 35, INK, 700)
        x = 70
        for i, v in enumerate(parts):
            w = 936*v/sum(parts)
            p.box(x, y+72, w-4, 77, (TEAL, SEA)[i] if not j else (FIRE, "#c05c20")[i], 12)
            vstr = f"{v/sum(parts):.2%}" if j else f"{v}/3"
            p.center(x+(w-4)/2, y+122, f"{labels[i]}   {vstr}", 32, WHITE)
            x += w
        p.text(72, y+193, note, 30, MUTED)
    p.path("M72 457H1007", GRID, 2)
    return p.finish("给位置 2 的权重是 2/3，预测乙的概率是 73.11%。")


def bottleneck():
    p = Card(1, "算力与带宽", "搬数据和做计算，谁拖慢了谁？",
             "同一块假想 GPU，输入从 1 行换成 256 行。条越长，用时越久。")
    p.label(68, 234, 164, 54, "搬运", PEACH, FIRE)
    p.label(244, 234, 164, 54, "计算", MINT, SEA)
    p.text(1005, 273, "理想耗时下界 · 微秒", 31, MUTED, 500, "end")
    for j, m in enumerate([1, 256]):
        _, comp, mem = w01.gemm_model(m, 4096, 4096, 300, 2)
        top = 320 + j*198
        p.text(70, top+33, f"{m} 行", 36, INK, 700)
        p.text(70, top+83, "等数据" if mem > comp else "等计算", 31, FIRE if not j else TEAL, 700)
        for i, (t, c) in enumerate([(mem, ORANGE), (comp, TEAL)]):
            x, y = 246, top+67*i
            p.box(x, y, 610, 44, "#f1f4f2", 7)
            p.box(x, y, t/30*610, 44, c, min(7, t*9))
            p.text(1007, y+35, f"{t:.3f}", 35, INK if t == max(comp, mem) else MUTED, 700, "end")
        p.text(246, top+159, f"至少需要 {max(comp, mem):.3f} 微秒", 30, MUTED)
    p.path("M70 498H1005", GRID, 2)
    return p.finish("两项工作能充分重叠时，较长的那条决定下界。")


def averages():
    p = Card(2, "梯度同步", "两张卡的平均数，能直接平均吗？",
             "圆片代表有效 token，数字是它对同一个参数的梯度。")
    for left, label, values, color, fill in [(68, "卡 A", [1], SEA, MINT), (551, "卡 B", [2, 2], FIRE, PEACH)]:
        p.box(left, 241, 460, 137, fill, 21)
        p.text(left+30, 298, label, 37, color, 700)
        p.text(left+30, 348, f"{len(values)} 个 token", 31, color)
        for i, val in enumerate(values):
            cx = left+320+100*i-(len(values)-1)*50
            p.dot(cx, 310, 43, color)
            p.center(cx, 324, str(val), 41, WHITE)
    naive, weighted = w02.gradient_demo(2)
    for j, (label, formula, note) in enumerate([
        ("两卡等权", f"(1 + 2) ÷ 2 = {naive:.2f}", "卡 A 唯一的 token 占了一半权重"),
        ("按 token 等权", f"(1 + 2 + 2) ÷ 3 ≈ {weighted:.2f}", "每个 token 都占三分之一的权重")]):
        y = 410 + j*142
        p.label(68, y, 240, 62, label, PEACH if not j else MINT, FIRE if not j else TEAL)
        p.text(342, y+48, formula, 42, INK, 700)
        p.text(344, y+100, note, 31, MUTED)
    p.path("M68 530H1008", GRID, 2)
    return p.finish("想让每个 token 等权，就用总梯度除以有效总数。")


def fragmentation():
    p = Card(3, "显存碎片", "空着 96 GiB，为什么还排队？",
             "每卡 40 GiB。训练要同一台机器上的两张卡，每张至少空 32 GiB。")
    p.label(67, 238, 258, 54, "空闲量 · GiB", MINT, SEA, 30)
    p.box(364, 244, 50, 43, "url(#hatch)", 6)
    p.text(430, 278, "小任务已占用", 31, FIRE)
    p.text(1006, 278, "每个小任务用 16 GiB", 29, MUTED, 500, "end")
    for j, policy in enumerate(("spread","pack")):
        pool = w03.cluster()
        for k in range(4):
            pool, _ = w03.place(pool, w03.Job(str(k), "api", 1, 16, 40), policy)
        _, fit = w03.place(pool, w03.Job("training", "train", 2, 32, 90), policy)
        x = 69 + 483*j
        p.text(x, 351, "分散放" if not j else "集中放", 37, INK, 700)
        p.label(x+211, 309, 241, 54, "可以开工" if fit else "放不下", SEA if fit else PEACH, WHITE if fit else FIRE, 31)
        for i, g in enumerate(pool):
            y = 384 + i*73
            p.text(x, y+38, g.name, 32, MUTED, 700)
            p.box(x+68, y, 380, 52, MINT, 8)
            used = (40-g.gib)*9.5
            if used:
                p.box(x+68, y, used, 52, "url(#hatch)", 6)
            if g.name in fit:
                p.box(x+68, y, 380, 52, TEAL, 8)
            p.center(x+68+(380+used)/2, y+38, g.gib, 33, WHITE if g.name in fit else SEA, 700)
        p.path(f"M{x} 520h450", GRID, 2, dash="7 8")
    p.path("M540 317V670", GRID, 2)
    return p.finish("先看每张卡够不够，再看够用的卡能否配成一组。")

def shared():
    p = Card(4, "KV 分页", "前 10 个 token 相同，为什么只省 8 格？",
             "每个小格放 1 个 token，4 格组成一页。这里仅复用完整的公共页。")
    pool = w04.Pool(4, 8)
    pool.admit("A", "one", range(13))
    saved = pool.admit("B", "one", [*range(10), 20, 21, 22])
    for row, name in enumerate(("A", "B")):
        y = 313+137*row
        p.text(66, y+53, f"请求 {name}", 32, INK, 700)
        for k, page in enumerate(pool.tables[name].pages):
            x = 200+205*k
            p.box(x, y, 190, 103, MINT if k < 2 else PEACH, 14)
            for r in range(4):
                i = k*4+r
                c = TEAL if i < 10 else FIRE if i < 13 else WHITE
                p.box(x+13+42*r, y+12, 36, 38, c, 6)
                if i < 13:
                    p.center(x+31+42*r, y+40, str(i+1) if i < 10 else name, 23, WHITE)
            p.center(x+95, y+88, f"页 {page}", 30, SEA if k < 2 else FIRE)
    p.center(398, 272, "整页都相同", 32, TEAL)
    p.center(808, 272, "从第 11 格开始不同", 31, FIRE)
    p.path("M203 301v-10h390v10 M614 301v-10h389v10", GRID, 3)
    for x in (295,500):
        p.path(f"M{x-11} 413v38M{x+11} 413v38", TEAL, 5)
    p.label(68, 595, 936, 77, f"各要 4 页，共用 {saved//4} 页，实际分配 {len(pool.refs)} 页。", SEA, WHITE, 35)
    return p.finish("第 9、10 格虽相同，但同页的后两格已经分叉。")


def quantization():
    p = Card(5, "4 位量化", "同一把短尺子，刻度越细越好吗？",
             "只画正数一侧。每把尺子都从 0 到第 7 格，格距决定量程。")
    for j, scale in enumerate([1, .125]):
        restored, _, _ = w05.quantize([7., .31], 4, 2, scale)
        y = 252+j*240
        p.label(68, y-14, 246, 58, f"格距 {scale}", (PEACH,MINT)[j], (FIRE,SEA)[j])
        p.text(343, y+27, f"0.31 → {restored[1]:g}", 35, INK, 700)
        p.text(695, y+27, f"7 → {restored[0]:g}", 35, INK, 700)
        p.box(86, y+99, 906, 57, (PEACH,MINT)[j], 9)
        for i in range(8):
            x = 110+122*i
            p.path(f"M{x} {y+100}v28", (FIRE,TEAL)[j], 4)
            p.center(x, y+199, f"{i*scale:g}", 29, MUTED)
        x = 110+122*.31/scale
        x2 = 110+122*round(.31/scale)
        p.path(f"M{x} {y+61}V{y+83}L{x2} {y+100}", INK, 4)
        p.dot(x, y+61, 7, INK)
        p.dot(x2, y+100, 10, WHITE, INK, 4)
        p.text(x+17, y+76, "0.31", 29, INK, 700)
        p.dot(964, y+100, 10, WHITE, FIRE, 5)
        p.text(982, y+76, "7 在这里" if not j else "7 超出范围", 29, FIRE, 700, "end")
    p.path("M72 471H1007", GRID, 2)
    return p.finish("刻度变细，小数记得更准，大数却可能被截断。")


def temperature():
    p = Card(6, "采样温度", "模型没变，为什么选词概率变了？",
             "只在词 0 和词 1 中选一个。先把分数除以温度，再换成概率。")
    p.label(240, 236, 600, 66, "同一组分数     0    和    ln 4", SEA, WHITE, 34)
    p.path("M540 303V330H305V353 M540 330H775V353", TEAL, 4)
    for j, t in enumerate((1, 2)):
        px = 305+j*470
        prob = math.exp(w06.logprob(w06.fold(w06.PROMPT), 1, t))
        p.center(px, 390, f"温度 {t}", 37, INK, 700)
        p.center(px, 437, f"取指数后    1  比  {4 if t == 1 else 2}", 30, MUTED)
        for i in range(15):
            x, y = px-132+66*(i%5), 485+51*(i//5)
            one = i < round(prob*15)
            p.dot(x, y, 23, TEAL if one else PEACH)
            p.center(x, y+10, str(int(one)), 26, WHITE if one else FIRE, 700)
        p.center(px, 665, f"选 1 的概率   {round(15*prob)}/15", 34, TEAL, 700)
    p.path("M540 363V663", GRID, 2)
    return p.finish("温度升高，两个词的概率更接近，排名仍相同。")


def visible():
    p = Card(7, "特征时间", "数据已经发生，当时就能用吗？",
             "第 98 秒产生一条新读数，模型在第 100 秒做决定。")
    event, now = 98, 100
    x = lambda t: 235 + 181*(t-98)
    p.box(x(now), 292, 1024-x(now), 362, "#fff5e7", 12)
    p.label(x(now)-129, 236, 258, 58, "决策时刻", SEA, WHITE)
    p.path(f"M{x(now)} 352V654", SEA, 4, dash="8 10")
    for i in range(98, 103):
        p.center(x(i), 339, f"{i} 秒", 29, MUTED)
    for j, lag in enumerate((2, 3)):
        delayed = w07.Row(event, event+lag, 1.7)
        val = w07.snapshot([w07.Row(40,70,.2), delayed], now)
        y = 407+j*146
        p.text(69, y+11, f"晚 {lag} 秒", 32, INK, 700)
        p.path(f"M{x(event)} {y}H{x(102)}", GRID, 5)
        p.path(f"M{x(event)} {y}H{x(event+lag)}", TEAL if not j else ORANGE, 15)
        p.dot(x(event), y, 14, WHITE, SEA, 6)
        p.dot(x(event+lag), y, 17, TEAL if not j else FIRE, WHITE, 4)
        p.center(x(event), y+60, "产生", 31, MUTED)
        p.label(x(event+lag)-61, y+23, 122, 59, "可读", MINT if not j else PEACH, SEA if not j else FIRE, 29)
        p.text(1006, y-24, "能用新值" if val == 1.7 else "只能用旧值", 31,
               TEAL if not j else FIRE, 700, "end")
    return p.finish("训练回放要查，做决定的那一刻能读到什么？")


def latency():
    p = Card(8, "分块预填充", "第一位更快了，另一位呢？",
             "同时到达。A 输入 128 个 token，B 输入 256 个，各输出两个。")
    req = [w08.Request(0,0,128,2), w08.Request(1,0,256,2)]
    rows = [w08.replay(req,2,c) for c in (0,128)]
    p.dot(82,264,13,TEAL)
    p.text(109,275,"首个输出",31,SEA)
    p.dot(340,264,13,WHITE,FIRE,5)
    p.text(369,275,"第二个输出",31,FIRE)
    p.text(1005,275,"模拟时间 · 毫秒",30,MUTED,500,"end")
    for j, states in enumerate(rows):
        y = 374+182*j
        p.label(64, y-40, 190, 121, "不限" if not j else "限 128", PEACH if not j else MINT, FIRE if not j else SEA, 35)
        for k, state in enumerate(states):
            yy = y+78*k
            p.center(304, yy+11, "AB"[k], 34, INK)
            p.path(f"M346 {yy}H1000", GRID, 4)
            for i, t in enumerate(state.tokens):
                tx = 346 + t*43
                if not i:
                    p.path(f"M346 {yy}H{tx}", TEAL, 7)
                    p.dot(tx, yy, 14, TEAL)
                else:
                    p.dot(tx, yy, 14, WHITE, FIRE, 5)
                p.center(tx, yy-24, f"{t:.2f}", 29, TEAL if not i else FIRE)
    p.path("M64 493H1004", GRID, 2)
    return p.finish("每轮共用 128 个输入名额。A 先拿到，B 得等。")


ART = [attention, bottleneck, averages, fragmentation, shared, quantization, temperature, visible, latency]


if __name__ == "__main__":
    for i, draw in enumerate(ART):
        (ROOT / f"assets/learn-{i:02}.svg").write_text(draw(), encoding="utf-8")
