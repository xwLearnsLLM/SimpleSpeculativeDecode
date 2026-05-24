from DraftABC import DraftABC
import collections
import numpy as np


# 多阶 hashed histogram 模型 (Multi-Order-Hashed-Histogram, MOHH)
# 2阶及以上采用hash压缩上下文空间
class DraftMOHH (DraftABC) :
    def __init__(self, vocab_size, max_order, hash_table_size):
        self.vocab_size = vocab_size
        self.max_order = max_order
        self.hash_table_size = hash_table_size
        self.max_context_len = max_order
        self.histograms = [None] + [{} for _ in range(max_order)]
        self.past_seen_toks = collections.deque()

    # ---------- 工具 ----------
    @staticmethod
    def _hash_context(toks):
        h = 0x9e3779b9  # 64 位黄金比例常数
        for t in toks:
            h = ((h << 5) + h) ^ t
            h &= 0xffffffff  # 保持 32 位（可防止 Python 整数无限增高）
        return h % 262144   # 题目建议的约 262144

    # ---------- 读入 tok ----------
    def reset_request(self):
        """清空当前请求的 past_seen_toks（不删除直方图）"""
        self.past_seen_toks.clear()

    def input_one_tok(self, tok_id):
        '''
        输入一个tok，使用这个tok更新 histogram
        '''
        seq_len = len(self.past_seen_toks)
        # 可以更新的最大阶数
        upd_orders = min(self.max_order, seq_len)
        
        # 先转换为list以支持切片操作
        toks_list = list(self.past_seen_toks)
        for order in range(1, upd_orders + 1):
            # 取出最近的 order 个 tok 作为上下文
            ctx = tuple(toks_list[-order:])  # 修复：先转list再切片
            if order == 1:
                key = ctx[0]                 # 1 阶直接用 tok_id 当键
            else:
                key = self._hash_context(ctx)

            hist = self.histograms[order].get(key)
            if hist is None:
                hist = np.zeros(self.vocab_size, dtype=np.int64)
                self.histograms[order][key] = hist
            hist[tok_id] += 1

        # 将当前 tok 加入队列，维护长度上限
        self.past_seen_toks.append(tok_id)
        if len(self.past_seen_toks) > self.max_context_len:
            self.past_seen_toks.popleft()

    def input_n_toks(self, tok_list):
        """顺序读入一列 tok（用于 prefill）"""
        for tid in tok_list:
            self.input_one_tok(tid)

    def input_prefill_toks(self, tok_list):
        """在新请求开始前清空历史，随后 prefill 这列 tok"""
        self.reset_request()
        self.input_n_toks(tok_list)

    # ---------- 预测 ----------
    def _most_likely_from_ctx(self, ctx_seq):
        """
        给出完整的上下文序列（list / deque），返回最高概率的 tok‑id 及其概率。
        如果找不到任何直方图，返回 None。
        """
        # 修复：统一转换为list以支持切片
        seq_list = list(ctx_seq)
        seq_len = len(seq_list)
        
        for order in range(min(self.max_order, seq_len), 0, -1):
            ctx = tuple(seq_list[-order:])  # 修复：使用list切片
            key = ctx[0] if order == 1 else self._hash_context(ctx)
            hist = self.histograms[order].get(key)
            if hist is None:
                continue
            tot = hist.sum()
            if tot == 0:
                continue
            max_cnt = hist.max()
            best_tok = int(hist.argmax())
            prob = max_cnt / tot
            return best_tok, prob
        return None

    def generate_next_one_draft_tok(self):
        """根据当前 past_seen_toks 生成一个 Top‑1 草稿 tok（若失败返回 None）"""
        return self._most_likely_from_ctx(self.past_seen_toks)

    # ---------- 连续生成 ----------
    def get_n_draft_toks(self, n_max_draft_toks, n_min_probability):
        """
        递归地生成最多 n_max_draft_toks 个草稿 tok，并在整体概率低于
        n_min_probability 时提前停止。返回 (tok_id, prob) 的 list。
        """
        # 为了不影响真实的 past_seen_toks，使用副本进行模拟
        ctx = list(self.past_seen_toks)
        result = []
        chain_prob = 1.0
        for _ in range(n_max_draft_toks):
            tup = self._most_likely_from_ctx(ctx)
            if tup is None:               # 任何上下文都找不到直方图 → 失败
                break
            tok, prob = tup
            chain_prob *= prob
            if chain_prob < n_min_probability:
                break
            result.append(tok)
            # 模拟已经生成的 tok 进入上下文
            ctx.append(tok)
        return result
