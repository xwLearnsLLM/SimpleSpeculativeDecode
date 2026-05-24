import DrafterABC
import collections
import numpy as np

class Drafter :
    # ---------- 初始化 ----------
    def __init__(self, vocab_size, learning_rate=0.01):
        """
        :param vocab_size: tok_id的取值范围 (0..vocab_size-1)
        :param learning_rate: 权重更新的学习率，控制调整幅度
        """
        self.vocab_size = vocab_size
        self.learning_rate = learning_rate
        
        # 1/2/3阶直方图存储
        self.histograms = {
            1: {},  # key: tok_id (int)
            2: {},  # key: hash值
            3: {}   # key: hash值
        }
        
        # 权重表：key是1阶上下文(tok_id)，value是[w1,w2,w3]
        # 代表三个阶数预测器的权重
        self.context_weights = {}  # tok_id -> np.ndarray([w1,w2,w3])
        
        # 已见到的tok队列
        self.past_seen_toks = collections.deque()
        
        # 最大上下文长度（防止无限增长）
        self.max_context_len = 64

    # ---------- 工具函数 ----------
    @staticmethod
    def _hash_context(toks):
        """将tok序列散列到0..262143"""
        h = 0x9e3779b9
        for t in toks:
            h = ((h << 5) + h) ^ t
            h &= 0xffffffff
        return h % 262144

    def _get_distribution_from_ctx(self, ctx_seq, order):
        """
        获取指定上下文的完整概率分布
        返回: (tok概率数组, 总次数) 或 (None, 0) 如果直方图不存在
        """
        seq_len = len(ctx_seq)
        if seq_len < order:
            return None, 0
            
        ctx = tuple(list(ctx_seq)[-order:])
        key = ctx[0] if order == 1 else self._hash_context(ctx)
        
        hist = self.histograms[order].get(key)
        if hist is None:
            return None, 0
            
        total = hist.sum()
        if total == 0:
            return None, 0
            
        # 返回归一化的概率分布
        return hist.astype(np.float64) / total, total

    # ---------- 权重管理 ----------
    def _get_or_init_weights(self, tok_id):
        """获取或初始化某1阶上下文对应的权重"""
        if tok_id not in self.context_weights:
            # 初始权重设为相等，且保证总和为1
            self.context_weights[tok_id] = np.ones(3, dtype=np.float64) / 3.0
        return self.context_weights[tok_id]

    def _update_weights(self, ctx_seq, actual_tok):
        """
        PAQ风格的权重更新：
        1. 获取三个预测器的概率分布
        2. 计算加权混合预测
        3. 对每个预测器：若其对真实tok的预测概率 > 混合概率，则奖励；否则惩罚
        """
        if len(ctx_seq) == 0:
            return
            
        # 使用最近的1个tok作为权重上下文
        weight_ctx = ctx_seq[-1]
        weights = self._get_or_init_weights(weight_ctx)
        
        # 获取三个预测器的概率分布
        distributions = []
        for order in [1, 2, 3]:
            dist, total = self._get_distribution_from_ctx(ctx_seq, order)
            distributions.append(dist)
        
        # 如果所有预测器都不可用，不更新
        if all(d is None for d in distributions):
            return
        
        # 对None的分布用均匀分布填充，避免计算问题
        uniform_dist = np.ones(self.vocab_size, dtype=np.float64) / self.vocab_size
        valid_dists = []
        valid_weights = []
        for i, dist in enumerate(distributions):
            if dist is not None:
                valid_dists.append(dist)
                valid_weights.append(weights[i])
            # 如果某阶预测器不可用，不用它的权重
        
        if len(valid_dists) == 0:
            return
            
        # 计算加权混合预测 (PAQ的加权平均混合)
        valid_weights = np.array(valid_weights)
        valid_weights = valid_weights / valid_weights.sum()  # 归一化
        mix_pred = np.zeros(self.vocab_size, dtype=np.float64)
        for w, dist in zip(valid_weights, valid_dists):
            mix_pred += w * dist
        
        # 对真实tok的混合预测概率
        mix_prob_of_actual = mix_pred[actual_tok]
        
        # PAQ风格的权重更新：预测准确的模型奖励，不准确的惩罚
        # 更新规则：w_i = w_i + learning_rate * (p_i(y) - p_mix(y))
        # 如果p_i(y) > p_mix(y)，权重增加；否则减少
        for i, dist in enumerate(distributions):
            if dist is None:
                continue  # 不更新不可用的预测器
                
            pred_prob_of_actual = dist[actual_tok]
            weight_delta = self.learning_rate * (pred_prob_of_actual - mix_prob_of_actual)
            
            # 限制权重最小值，避免权重变为负数
            new_weight = max(1e-6, weights[i] + weight_delta)
            weights[i] = new_weight
        
        # 重新归一化权重，使其总和为1
        weights[:] = weights / weights.sum()

    # ---------- 输入tok ----------
    def reset_request(self):
        """清空当前请求的past_seen_toks"""
        self.past_seen_toks.clear()

    def input_one_tok(self, tok_id):
        """
        输入一个tok，更新直方图和权重
        """
        # 在更新直方图前，先基于当前上下文更新权重（学习）
        if len(self.past_seen_toks) > 0:
            self._update_weights(self.past_seen_toks, tok_id)
        
        # 更新1/2/3阶直方图
        seq_len = len(self.past_seen_toks)
        
        # 更新1阶
        if seq_len >= 0:  # 1阶只需要当前tok作为历史
            key = tok_id  # 1阶上下文是下一个tok的前一个tok
            # 注意：这里需要特别处理，因为我们是在输入新tok
            # 实际上，我们应该用过去的历史来预测当前tok
            pass
        
        # 更合理的做法：用历史上下文预测当前输入的tok
        for order in [1, 2, 3]:
            if seq_len >= order:
                ctx = tuple(list(self.past_seen_toks)[-order:])
                if order == 1:
                    key = ctx[0]
                else:
                    key = self._hash_context(ctx)
                
                hist = self.histograms[order].get(key)
                if hist is None:
                    hist = np.zeros(self.vocab_size, dtype=np.int64)
                    self.histograms[order][key] = hist
                hist[tok_id] += 1
        
        # 将当前tok加入队列
        self.past_seen_toks.append(tok_id)
        if len(self.past_seen_toks) > self.max_context_len:
            self.past_seen_toks.popleft()

    def input_n_toks(self, tok_list):
        """顺序读入一列tok"""
        for tid in tok_list:
            self.input_one_tok(tid)

    def input_prefill_toks(self, tok_list):
        """在新请求开始前清空历史，随后prefill"""
        self.reset_request()
        self.input_n_toks(tok_list)

    # ---------- 预测 ----------
    def _mixed_prediction_from_ctx(self, ctx_seq):
        """
        核心函数：从上下文获取混合预测概率分布
        返回: (best_tok_id, best_prob, mix_distribution) 或 None
        """
        if len(ctx_seq) == 0:
            return None
            
        # 获取权重上下文（最近1个tok）
        weight_ctx = ctx_seq[-1]
        weights = self._get_or_init_weights(weight_ctx)
        
        # 获取三个预测器的概率分布
        distributions = []
        valid_orders = []
        for order in [1, 2, 3]:
            dist, total = self._get_distribution_from_ctx(ctx_seq, order)
            if dist is not None:
                distributions.append(dist)
                valid_orders.append(order)
        
        if len(distributions) == 0:
            return None
        
        # 只使用有效预测器的权重
        valid_weights = np.array([weights[i-1] for i in valid_orders])  # i-1因为weights索引0开始
        valid_weights = valid_weights / valid_weights.sum()
        
        # 加权混合（PAQ的核心思想）
        mix_dist = np.zeros(self.vocab_size, dtype=np.float64)
        for w, dist in zip(valid_weights, distributions):
            mix_dist += w * dist
        
        # 找到最高概率的tok
        best_tok = int(mix_dist.argmax())
        best_prob = mix_dist[best_tok]
        
        return best_tok, best_prob, mix_dist

    def generate_next_one_draft_tok(self):
        """生成一个Top-1草稿tok"""
        result = self._mixed_prediction_from_ctx(self.past_seen_toks)
        if result is None:
            return None
        tok, prob, _ = result
        return tok, prob

    # ---------- 连续生成 ----------
    def get_n_draft_toks(self, n_max_draft_toks=4, n_min_probability=0.1):
        """
        生成最多n_max_draft_toks个草稿tok，整体概率低于阈值时停止
        """
        ctx = list(self.past_seen_toks)
        result = []
        chain_prob = 1.0
        
        for _ in range(n_max_draft_toks):
            pred = self._mixed_prediction_from_ctx(ctx)
            if pred is None:
                break
                
            tok, prob, _ = pred
            chain_prob *= prob
            if chain_prob < n_min_probability:
                break
                
            result.append(tok)
            ctx.append(tok)
        
        return result

    # ---------- Top-K候选 ----------
    def _top_k_from_ctx(self, ctx_seq, k):
        """获取Top-K tok及其概率"""
        result = self._mixed_prediction_from_ctx(ctx_seq)
        if result is None:
            return []
            
        _, _, mix_dist = result
        
        # 取Top-K
        top_idx = np.argsort(mix_dist)[::-1][:k]
        candidates = []
        for idx in top_idx:
            prob = mix_dist[idx]
            if prob <= 0:
                break
            candidates.append((int(idx), prob))
        
        return candidates

    # ---------- 树型生成 ----------
    def generate_next_draft_toks_tree(self, n_tree_depth=4, n_min_probability=0.1, branch_factor=3):
        """
        生成投机树，每个节点取Top-K继续扩展
        返回所有叶节点的草稿链
        """
        base_ctx = list(self.past_seen_toks)
        nodes = [([], 1.0, 0)]  # (已生成toks, 累积概率, 深度)
        leaves = []
        
        while nodes:
            spec, cum_prob, depth = nodes.pop()
            
            if depth >= n_tree_depth:
                leaves.append(spec)
                continue
            
            cur_ctx = base_ctx + spec
            cands = self._top_k_from_ctx(cur_ctx, branch_factor)
            
            if not cands:
                leaves.append(spec)
                continue
            
            for tok, prob in cands:
                new_cum = cum_prob * prob
                if new_cum < n_min_probability:
                    continue
                nodes.append((spec + [tok], new_cum, depth + 1))
        
        return leaves

