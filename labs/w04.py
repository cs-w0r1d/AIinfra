"""教学用 KV 分页器。只模拟整块前缀共享，不加载模型，不做速度预测。"""

import argparse
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    namespace: str
    tokens: tuple[int, ...]
    pages: tuple[int, ...]


class Pool:
    """只保留活跃请求，假设每次接纳的 prompt 已算完才能接纳下一条。"""

    def __init__(self, size: int, capacity: int):
        if min(size, capacity) < 1:
            raise ValueError("size and capacity must be positive")
        self.size = size
        self.capacity = capacity
        self.free = list(reversed(range(capacity)))
        self.refs = Counter()
        self.tables = {}

    def lookup(self, namespace, tokens):
        # 教学用线性扫描。相同块的 token 只有在整个历史也匹配时才可复用。
        best = ()
        for old in self.tables.values():
            if namespace != old.namespace:
                continue
            common = 0
            for x, y in zip(tokens, old.tokens):
                if x != y:
                    break
                common += 1
            # 本模型没有缓存 logits，至少保留一个 token 重算。
            hit_pages = min(common, len(tokens) - 1) // self.size
            if hit_pages > len(best):
                best = old.pages[:hit_pages]
        return best

    def admit(self, name, namespace, tokens):
        tokens = tuple(tokens)
        if not tokens or name in self.tables:
            raise ValueError("need a nonempty prompt and a new request id")
        shared = self.lookup(namespace, tokens)
        required = (len(tokens) + self.size - 1) // self.size
        new = required - len(shared)
        if new > len(self.free):
            return None  # 未提交状态前拒绝，不泄漏引用或空闲页
        pages = shared + tuple(self.free.pop() for _ in range(new))
        self.refs.update(pages)
        self.tables[name] = Table(namespace, tokens, pages)
        self.check()
        return len(shared) * self.size

    def release(self, name):
        for page in self.tables.pop(name).pages:
            self.refs[page] -= 1
            if self.refs[page] == 0:
                del self.refs[page]
                self.free.append(page)
        self.check()

    def check(self):
        owners = Counter(p for t in self.tables.values() for p in t.pages)
        assert self.refs == owners
        assert set(self.free).isdisjoint(owners)
        assert set(self.free) | set(owners) == set(range(self.capacity))
        assert len(self.free) + len(owners) == self.capacity
        history = {}
        for table in self.tables.values():
            n = len(table.tokens)
            assert len(table.pages) == (n + self.size - 1) // self.size
            for index, page in enumerate(table.pages, 1):
                if owners[page] > 1:
                    end = index * self.size
                    assert end <= n
                    key = (table.namespace, table.tokens[:end])
                    assert history.setdefault(page, key) == key

    def report(self, kv_heads):
        logical = sum(len(t.pages) for t in self.tables.values())
        tail = sum((-len(t.tokens)) % self.size for t in self.tables.values())
        # 32 层，K 和 V 各有 kv_heads 个头，每头 128 维，BF16。
        token_bytes = 32 * 2 * kv_heads * 128 * 2
        used_mib = len(self.refs) * self.size * token_bytes / 2**20
        print(f"physical={len(self.refs)} free={len(self.free)} "
              f"saved_pages={logical - len(self.refs)} "
              f"tail_slots={tail} KV={used_mib:.3f} MiB")


def self_test():
    p = Pool(4, 3)
    assert p.admit("a", "one", range(8)) == 0
    assert p.lookup("two", tuple(range(9))) == ()
    assert p.lookup("one", (99,) + tuple(range(1, 9))) == ()
    assert p.admit("b", "one", range(8)) == 4  # 对齐边界仍需算最后一块
    before = (p.refs.copy(), p.free.copy(), p.tables.copy())
    assert p.admit("c", "one", range(9)) is None
    assert (p.refs, p.free, p.tables) == before
    p.release("a")
    assert len(p.refs) == 2
    assert p.admit("c", "one", range(9)) == 8
    assert p.tables["c"].pages == (0, 2, 1)  # 物理页无需连续
    p.release("b")
    p.release("c")
    assert not p.refs and len(p.free) == p.capacity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-size", type=int, default=4, help="每页 token 数")
    parser.add_argument("--capacity", type=int, default=8, help="物理页总数")
    parser.add_argument("--prefix", type=int, default=10, help="公共 token 数")
    parser.add_argument("--isolate", action="store_true", help="使用不同的缓存命名空间")
    parser.add_argument("--kv-heads", type=int, choices=[1, 2, 4, 8, 16, 32], default=8)
    args = parser.parse_args()
    if min(args.capacity, args.block_size) < 1 or args.prefix < 0:
        parser.error("capacity 和 block-size 必须为正，prefix 不能为负")
    if not __debug__:
        parser.error("请去掉 -O，让自检断言生效")
    self_test()
    print("self-test OK")
    pool = Pool(args.block_size, args.capacity)
    prefix = tuple(range(args.prefix))
    for name, ns, suffix in [("A", "m1", (11, 12, 13)),
                             ("B", "m2" if args.isolate else "m1", (21, 22, 23))]:
        hit = pool.admit(name, ns, prefix + suffix)
        if hit is None:
            print(f"{name} rejected")
            pool.check()
        else:
            print(f"{name} hit_tokens={hit} pages={pool.tables[name].pages}")
        pool.report(args.kv_heads)
    for name in list(pool.tables):
        pool.release(name)
        print(f"release {name}")
        pool.report(args.kv_heads)


if __name__ == "__main__":
    main()
