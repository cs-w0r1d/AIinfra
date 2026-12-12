"""公开用例。评分器和课程回归测试共用这组输入及独立期望值。"""
from copy import deepcopy
import math
import unittest

from labs.deep06 import Example
from labs.w03 import GPU, Job, cluster


class Cases(unittest.TestCase):
    """api 由调用方绑定到一道练习或整套参考解。"""

    def close(self, actual, expected, hint):
        self.assertIsInstance(actual, type(expected), hint)
        self.assertEqual(len(actual), len(expected), hint)
        for i, (a, b) in enumerate(zip(actual, expected)):
            self.assertTrue(math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-9),
                            f"{hint}，下标 {i} 期望 {b:.9g}，实际 {a!r}")

    def test_bpe(self):
        replace = self.api.replace
        ids = [7, 7, 7, 1, 7, 7]
        self.assertEqual(replace(ids, (7, 7), 256), [256, 7, 1, 256], "合并不可重叠")
        self.assertEqual(ids, [7, 7, 7, 1, 7, 7], "保留原文档")
        self.assertEqual(replace([1, 2, 1, 2, 1], (1, 2), 257), [257, 257, 1], "连续命中")
        self.assertEqual(replace([3], (3, 3), 256), [3], "单个 ID")
        self.assertEqual(replace([], (1, 2), 256), [], "空文档")

    def test_rope(self):
        rope = self.api.rope
        x = [1., 2., 3., 4.]
        self.close(rope(x, 0), x, "位置 0")
        self.close(rope([1., 0., 0., 1.], 3, 4),
                   [math.cos(3), math.sin(3), -math.sin(1.5), math.cos(1.5)], "第二对频率")
        self.close(rope([0., 0., 1., 0.], 100),
                   [0., 0., math.cos(1), math.sin(1)], "默认底数 10000")
        self.close(rope(rope(x, 7), -7), [1., 2., 3., 4.], "反向旋转应还原")
        self.assertEqual(x, [1., 2., 3., 4.], "保留原向量")
        for bad in ([], [1., 2., 3.]):
            with self.assertRaises(ValueError, msg="只接受非空偶数维"):
                rope(bad, 1)

    def test_online_softmax(self):
        online = self.api.online
        keys = [[1000.], [1000.], [1000. + math.log(2)], [5000.]]
        values = [[1., 2.], [3., 6.], [8., 4.], [99., 99.]]
        for tile in (1, 2, 4):
            self.close(online([1.], keys, values, tile, 3), [5., 4.],
                       f"tile={tile}，新峰值与不可见尾项")
        # 除以 sqrt(2) 后两项权重之比应为 3:1。
        keys = [[math.sqrt(2) * math.log(3), 0.], [0., 0.]]
        self.close(online([1., 1.], keys, [[2.], [6.]], 1, 2), [3.], "点积缩放及峰值下降")

    def test_gradients(self):
        mean = self.api.token_mean
        self.close(mean([[1., 6.], [3., -2.]], [1, 3]), [2.5, 0.], "按 token 加权")
        self.close(mean([[math.nan], [4.], [10.]], [0, 2, 1]), [6.], "空 rank 不能污染结果")
        for rows, counts in [([], []), ([[]], [1]), ([[1], [2, 3]], [1, 1]),
                             ([[1]], [0]), ([[1]], [1, 2]), ([[1], [2]], [-1, 2])]:
            with self.assertRaises(ValueError, msg=f"非法输入 {rows}, {counts}"):
                mean(rows, counts)

    def test_placement(self):
        place = self.api.place
        gang = Job("train", "team", 2, 32, 90)
        pool = (GPU("A0", "A"), GPU("A1", "A", 40, 10),
                GPU("B0", "B"), GPU("B1", "B", 10, 100))
        self.assertEqual(place(pool, gang, "pack"), (pool, ()), "同机凑不齐两张卡")
        remaining = (GPU("A0", "A", 8, 10), pool[1], GPU("B0", "B", 8, 10), pool[3])
        self.assertEqual(place(pool, gang, "pack", False), (remaining, ("A0", "B0")), "允许跨机")
        small = Job("api", "team", 1, 4, 10)
        self.assertEqual(place(cluster(), small, "spread")[1], ("A0",), "同分取最小卡名")
        self.assertEqual(place(remaining, small, "pack")[1], ("A0",), "装紧")
        self.assertEqual(place(remaining, small, "spread")[1], ("B1",), "分散")

    def test_gqa(self):
        append = self.api.append
        cache = []
        q = [[0.], [1.], [0.], [1.]]
        first = ([[0.], [0.]], [[2.], [6.]])
        second = ([[math.log(3)], [-math.log(3)]], [[10.], [14.]])
        expected = deepcopy([first, second])
        self.assertEqual(append(q, *first, cache), [[2.], [2.], [6.], [6.]], "按连续区间分组")
        rows = append(q, *second, cache)
        self.assertEqual(len(rows), 4)
        for h, v in enumerate([6., 8., 10., 8.]):
            self.close(rows[h], [v], f"第二步的查询头 {h}")
        self.assertEqual(cache, expected, "缓存中每步只保存 G 组")
        self.assertEqual(append(q, [[0.]], [[3.]], []), [[3.]] * 4, "单组共享")
        x = [[1., 2.], [3., 4.]]
        self.assertEqual(append(x, x, x, []), x, "每个查询头独占一组二维 KV")
        for args in [(q[:3], *first), (q, [], []), ([], *first), (q, first[0], [[0.]])]:
            with self.assertRaises(ValueError, msg="头数不合法时应先拒绝"):
                append(*args, cache)
        self.assertEqual(cache, expected, "失败时保留原缓存")

    def test_paged_attention(self):
        pool = self.api.Pool(2, 3)
        self.assertEqual(pool.admit("a", "v1", range(4)), 0, "首条请求")
        self.assertEqual(pool.admit("b", "v1", range(4)), 2, "末 token 需重算")
        before = deepcopy((pool.tables, pool.refs, pool.free))
        self.assertIsNone(pool.admit("c", "v1", range(5)), "缺页时拒绝")
        self.assertEqual((pool.tables, pool.refs, pool.free), before, "拒绝不泄漏引用")
        pool.release("a")
        self.assertIsNone(pool.admit("c", "v2", range(4)), "模型版本隔离")
        self.assertEqual(pool.admit("c", "v1", range(5)), 4, "共享者退出后仍可命中")
        self.assertEqual(pool.tables["c"].pages, (0, 2, 1), "支持非连续物理页")
        pool.release("b")
        pool.release("c")
        self.assertEqual(sorted(pool.free), [0, 1, 2], "全部归还")

    def test_quantization(self):
        quantize = self.api.quantize
        values, codes, scales = quantize([-14., -1.5, .5, 2.5, 3.5, 14.], 4, 6, .5)
        self.close(scales, [1.], "裁剪比例")
        self.assertEqual(codes, [-7, -2, 0, 2, 4, 7], "最近偶数和双端饱和")
        self.assertTrue(all(type(code) is int for code in codes), "码字应为整数")
        self.close(values, [-7., -2., 0., 2., 4., 7.], "还原")
        values, codes, scales = quantize([0., 0., 1.5, 1.1, -6.], 3, 2)
        self.close(scales, [1., .5, 2.], "全零组与尾组")
        self.assertEqual(codes, [0, 0, 3, 2, -3])
        self.close(values, [0., 0., 1.5, 1., -6.], "按组还原")

    def test_grpo(self):
        advantages = self.api.advantages
        batch = [Example((p,), (2,), r) for p, r in [(0, 1.), (1, 8.), (0, 0.), (1, 8.)]]
        a = .5 / (math.sqrt(.5) + 1e-6)
        self.close(advantages(batch), (a, 0., -a, 0.), "样本标准差、同分组和交错顺序")
        triple = [Example((1, 2), (3,), r) for r in (2., 0., 1.)]
        self.close(advantages(triple, .25), (.8, -.8, 0.), "稳定项加在标准差外")
        self.close(advantages(batch[1::2], 0.), (0., 0.), "稳定项为零时同分组仍返回零")
        with self.assertRaises(ValueError, msg="缺少同组回答"):
            advantages(batch[:-1])

    def test_point_in_time(self):
        snapshot = self.api.snapshot
        rows = [("A", 8, 11, 2.), ("B", 10, 10, 0.), ("A", 8, 8, 1.),
                ("C", 12, 9, 7.), ("A", 7, 10, 9.), ("B", 3, 5, 3.)]
        self.assertEqual(snapshot(rows, 10), {"A": 1., "B": 0.}, "双时间边界与晚到旧事件")
        self.assertEqual(snapshot(rows[::-1], 11), {"A": 2., "B": 0.}, "更正可见且不依赖输入顺序")
        self.assertEqual(snapshot(rows, 4), {}, "无可见记录")

    def test_capacity(self):
        goodput = self.api.goodput
        traces = [(100., [150., 160., 190.]), (10., [61.]), (50., [80., 101.]),
                  (300., [310.]), (100., [200., 1010.])]
        self.close(goodput(traces, 50., 20.), (2, 2.), "含超时请求的整批时间窗与双阈值")
        self.close(goodput(traces[:3], 51., 21.), (3, 3 / .18), "毫秒转秒，按平均间隔判断")
        self.close(goodput(traces, 1., 1.), (0, 0.), "全部超时")
        for bad in ([], [(5., [5.])]):
            with self.assertRaises(ValueError, msg="无有效时间窗"):
                goodput(bad, 50., 20.)
