"""04 · PagedAttention 页分配。运行 python3 starters/grade.py paged_attention。"""
from labs.w04 import Pool as BasePool, Table


class Pool(BasePool):
    """沿用页查找、释放和守恒检查，只补全请求准入。"""

    def admit(self, name, namespace, tokens):
        """成功时返回复用的 token 数，空间不足返回 None。"""
        tokens = tuple(tokens)
        if not tokens or name in self.tables:
            raise ValueError("请提供非空提示和未使用的请求名")
        # TODO 约 10 行。self.lookup(namespace, tokens) 返回可共享页号元组。
        # 用 self.size 向上取整算总页数，扣掉共享页后检查 self.free。
        # 失败时任何状态都不能变。成功时从 self.free 末尾 pop 新页。
        # 用 self.refs.update(所有页号) 更新计数，写入 self.tables[name]。
        # 表项是 Table(namespace, tokens, 页号元组)。调用 self.check() 自检。
        raise NotImplementedError("先检查空闲页数，再提交页表和引用计数")
