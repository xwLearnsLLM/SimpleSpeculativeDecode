from DraftABC import DraftABC
import numpy as np



# 直方图统计模型 (长期模型) ------------------------------------------------
class HistModel :
    def __init__ (self, vocab_size, normalize_thresh=250) :
        self.normalize_thresh = normalize_thresh
        self.hist_sum  = 0
        self.hist      = np.zeros([vocab_size], dtype=np.uint16)
    
    def get_prob_of_tok (self, tok_id) :
        return self.hist[tok_id] / (self.hist_sum + 0.01)
    
    def add_tok (self, tok_id) :
        self.hist_sum     += 1
        self.hist[tok_id] += 1
        
        # 如果最频繁的tok的频率大于某个阈值，把所有hist除以2
        if np.max(self.hist) > self.normalize_thresh :
            self.hist >>= 1
            self.hist_sum = self.hist.sum()

    def get_largest_tok (self) :
        tok = np.argmax(self.hist)
        return tok, self.get_prob_of_tok(tok)



# 直方图统计模型 (单token短期模型) ------------------------------------------------
class SingleModel :
    def __init__ (self) :
        self.tok = -1
    
    def get_prob_of_tok (self, tok_id) :
        if self.tok == -1 :
            return 0.0
        else :
            return 0.9 if (self.tok==tok_id) else 0.0
    
    def add_tok (self, tok_id) :
        self.tok = tok_id

    def get_largest_tok (self) :
        return self.tok, self.get_prob_of_tok(self.tok)



# 近期窗口统计模型 (短期模型) ------------------------------------------------
class NearModel :
    def __init__ (self, near_count=3) :
        self.cursor    = 0
        self.near_toks = [-1] * near_count
    
    def get_prob_of_tok (self, tok_id) :
        count = 0
        for tok in self.near_toks :
            if tok == tok_id :
                count += 1
        return count / len(self.near_toks)
    
    def add_tok (self, tok_id) :
        self.near_toks[self.cursor] = tok_id
        self.cursor += 1
        self.cursor %= len(self.near_toks)

    def get_largest_tok (self) :
        tok = max(set(self.near_toks), key=self.near_toks.count)
        tok = max(0, tok)
        return tok, self.get_prob_of_tok(tok)



# HistModel 和 NearModel 的混合模型 ------------------------------------------------
class MixedModel :
    def __init__ (self, vocab_size, normalize_thresh=1024, near_count=3, learning_rate=0.02) :
        self.learning_rate = learning_rate
        self.hm = HistModel(vocab_size, normalize_thresh)
        self.nm = NearModel(near_count)
        self.hweight = 0.5
        self.nweight = 0.5
    
    def get_probs (self, tok_id) :
        h_prob = self.hm.get_prob_of_tok(tok_id)
        n_prob = self.nm.get_prob_of_tok(tok_id)
        mix_prob = (self.hweight * h_prob + self.nweight * n_prob) / (self.hweight + self.nweight)
        return h_prob, n_prob, mix_prob
    
    def add_tok (self, tok_id) :
        h_prob, n_prob, mix_prob = self.get_probs(tok_id)
        if h_prob > mix_prob : self.hweight += self.learning_rate
        else                 : self.hweight -= self.learning_rate
        if n_prob > mix_prob : self.nweight += self.learning_rate
        else                 : self.nweight -= self.learning_rate
        # self.hweight += (h_prob - mix_prob) * self.learning_rate
        # self.nweight += (n_prob - mix_prob) * self.learning_rate
        self.hweight = max(min(self.hweight, 1.0), 0.1)
        self.nweight = max(min(self.nweight, 1.0), 0.1)
        self.hm.add_tok(tok_id)
        self.nm.add_tok(tok_id)
    
    def get_prob_of_tok (self, tok_id) :
        _, _, mix_prob = self.get_probs(tok_id)
        return mix_prob
    
    def get_largest_tok (self) :
        tok1, _ = self.nm.get_largest_tok()
        tok2, _ = self.hm.get_largest_tok()
        tok3, _ = self.hm.get_largest_tok()
        prob1 = self.get_prob_of_tok(tok1)
        prob2 = self.get_prob_of_tok(tok2)
        prob3 = self.get_prob_of_tok(tok3)
        if   (prob1 >= prob2) and (prob1 >= prob3) : return tok1, prob1
        elif (prob2 >= prob1) and (prob2 >= prob3) : return tok2, prob2
        else                                       : return tok3, prob3
    
    def print_status (self) :
        print(f'pred_tok={self.get_largest_tok()[0]}, w1={self.hweight:.3f}, w2={self.nweight:.3f}')




# 多阶 混合 histogram - near 模型 (Multi-Order-Mixed-Histogram-and-Near, MOMHN)
class DraftMOMHN (DraftABC) :
    def __init__(self, vocab_size, max_order, enable_global) :
        self.vocab_size = vocab_size
        self.max_order  = max_order
        self.models_dict = [{} for _ in range(max_order)]
        self.near_toks = []
        self.enable_global = enable_global
    
    @staticmethod
    def _get_suffix (near_toks, max_order) :
        suffixs = []
        for order in range(max_order, 0, -1) :
            if len(near_toks) >= order :
                suffixs.append( tuple(near_toks[-order:]) )
        return suffixs

    def input_prefill_toks(self, tok_list):
        if not self.enable_global :
            for d in self.models_dict : d.clear()  # 对于新的请求，清空local 
        self.near_toks.clear()
        for tok_id in tok_list :
            self.input_one_tok(tok_id)

    def input_one_tok (self, tok_id) :
        for suffix in DraftMOMHN._get_suffix(self.near_toks, self.max_order) :
            order_m1 = len(suffix) - 1
            if suffix not in self.models_dict[order_m1] :
                if order_m1 >= 3 :                           # >3阶的模型
                    new_model = SingleModel()
                else :
                    new_model = HistModel(vocab_size=self.vocab_size)
                self.models_dict[order_m1][suffix] = new_model
            self.models_dict[order_m1][suffix].add_tok(tok_id) 
        
        self.near_toks.append(tok_id)
        if len(self.near_toks) > self.max_order :
            self.near_toks.pop(0)

    def get_n_draft_toks (self, n_max_draft_toks, n_min_probability):
        near_toks_tmp = list(self.near_toks)
        result = []
        chain_prob = 1.0

        for _ in range(n_max_draft_toks) :

            next_tok = None
            for    suffix in DraftMOMHN._get_suffix(near_toks_tmp, self.max_order) :
                order_m1 = len(suffix) - 1
                if suffix in self.models_dict[order_m1] : 
                    next_tok, prob = self.models_dict[order_m1][suffix].get_largest_tok()
                    break 
            
            if next_tok is None: # 任何上下文都找不到直方图 → 失败
                break
            
            chain_prob *= prob

            if chain_prob < n_min_probability:
                break

            result.append(next_tok)
            
            near_toks_tmp.append(next_tok) # 模拟已经生成的 tok 进入上下文
            if len(near_toks_tmp) > self.max_order :
                near_toks_tmp.pop(0)

        return result

