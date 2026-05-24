from DraftABC import DraftABC
import numpy as np
from Qwen25_05B_151665_32688 import MERGE_MAP



class SubstringFinder :
    def __init__ (self, window_size=65536, min_order=4, max_order=8) :
        self.max_order = max_order
        self.pos = 0
        self.array = np.ones([window_size], dtype=np.int32) * -1
        self.windows = [
            (None if (order < min_order) else 
             np.lib.stride_tricks.sliding_window_view(self.array, order))
            for order in range(max_order+1)
        ]
    
    def add_tok (self, tok_id) :
        self.array[self.pos] = tok_id 
        self.pos += 1
        self.pos %= len(self.array)
    
    def get_draft (self, order) :
        if self.pos < order :
            return None 
        else :
            sub = self.array[self.pos-order : self.pos].copy()

            pos_last = self.pos - 1
            pos_last %= len(self.array)
            tok_last = self.array[pos_last]
            self.array[pos_last] = -1          # 暂时标为无效，避免影响匹配算法

            window = self.windows[order]
            assert window is not None 

            matches = np.all(window == sub, axis=1)
            match_pos = np.where(matches)[0]
            
            self.array[pos_last] = tok_last 

            if len(match_pos) > 0 :
                return self.array[ match_pos[0] + order ]
            else :
                return None 



# 近邻token滑窗，用来作为context ------------------------------------------------
class NearWindow :
    def __init__ (self, window_size) :
        self.window_size = window_size
        self.window = []
    
    def clear (self) :
        self.window.clear()
    
    def add (self, tok_id) :
        self.window.append(tok_id)
        if len(self.window) > self.window_size :
            self.window.pop(0)
    
    def get_suffixs (self) :
        suffixs = []
        for order in range(self.window_size, 0, -1) :
            if len(self.window) >= order :
                suffixs.append( tuple(self.window[-order:]) )
        return suffixs
    
    def get_last_tok (self) :
        if len(self.window) > 0 :
            return self.window[-1]
        else :
            return None
    
    def clone (self) :
        window_clone = NearWindow(self.window_size)
        window_clone.window = list(self.window) 
        return window_clone



# 直方图统计模型 (长期模型) ------------------------------------------------
class HistModel :
    def __init__ (self, vocab_size, normalize_thresh=250) :
        self.normalize_thresh = normalize_thresh
        self.hist_sum  = 0
        self.hist      = np.zeros([vocab_size], dtype=np.uint8)
    
    def get_prob_of_tok (self, tok_id) :
        return self.hist[tok_id] / (self.hist_sum + 0.01)
    
    def add_tok (self, tok_id) :
        self.hist_sum     += 1
        self.hist[tok_id] += 1
        if self.hist.max() > self.normalize_thresh :   # 如果最频繁的tok的频率大于某个阈值，把所有hist除以2
            self.hist >>= 1
            self.hist_sum = self.hist.sum()

    def get_largest_tok (self) :
        tok = self.hist.argmax()
        return tok, self.get_prob_of_tok(tok)



# 直方图统计模型 (长期+短期混合) ------------------------------------------------
class MixModel :
    def __init__ (self, vocab_size, normalize_thresh=250) :
        self.normalize_thresh = normalize_thresh
        self.hist_sum  = 0
        self.hist      = np.zeros([vocab_size], dtype=np.uint8)
        self.last1     = -1
        self.last2     = -2
    
    def get_prob_of_tok (self, tok_id) :
        return self.hist[tok_id] / (self.hist_sum + 0.01)
    
    def add_tok (self, tok_id) :
        (self.last2, self.last1) = (self.last1, tok_id)
        self.hist_sum     += 1
        self.hist[tok_id] += 1
        if self.hist.max() > self.normalize_thresh :   # 如果最频繁的tok的频率大于某个阈值，把所有hist除以2
            self.hist >>= 1
            self.hist_sum = self.hist.sum()

    def get_largest_tok (self) :
        if self.last2 == self.last1 :
            tok = self.last1 
        else :
            tok = self.hist.argmax()
        return tok, self.get_prob_of_tok(tok)



# 多阶优先模型 (Multi-Order-P, MOP) ------------------------------------------------
class DraftMOP (DraftABC) :
    def __init__ (self, vocab_size, max_order, enable_global) :
        self.UseModel = MixModel
        self.vocab_size = vocab_size
        self.max_order  = max_order
        self.models_l_orders = [{} for _ in range(max_order-1)]   # 多阶段统计模型，针对local，其中local阶要低一个
        self.models_l_half = {}                                   # 半token统计模型，针对local
        self.enable_global = enable_global
        if enable_global :
            self.models_g_orders = [{} for _ in range(max_order)] # 多阶段统计模型，针对global
            self.models_g_half = {}                               # 半token统计模型，针对global 
        self.sf = SubstringFinder()
        self.window = NearWindow(max_order)

    def input_prefill_toks (self, tok_list) :
        for d in self.models_l_orders : d.clear()  # 对于新的请求，清空local 
        self.models_l_half.clear()                 # 对于新的请求，清空local 
        self.window.clear()
        for tok_id in tok_list :
            self.input_one_tok(tok_id)

    def input_one_tok (self, tok_id) :
        for suffix in self.window.get_suffixs() :
            len1 = len(suffix) - 1 

            if     len1 < len(self.models_l_orders) :
                if len1 >= 2 :                                    # 对于local且>2阶的模型
                    self.models_l_orders[len1][suffix] = tok_id   # 直接用单个符号，而不是直方图
                else :
                    if suffix not in self.models_l_orders[len1] :
                        self.models_l_orders[len1][suffix] = self.UseModel(self.vocab_size)
                    self.models_l_orders[len1][suffix].add_tok(tok_id) 

            if self.enable_global :
                if     len1 < len(self.models_g_orders) :
                    if len1 >= 3 :                                    # 对于local且>3阶的模型
                        self.models_g_orders[len1][suffix] = tok_id   # 直接用单个符号，而不是直方图
                    else :
                        if suffix not in self.models_g_orders[len1] :
                            self.models_g_orders[len1][suffix] = self.UseModel(self.vocab_size)
                        self.models_g_orders[len1][suffix].add_tok(tok_id) 
        
        last_tok = self.window.get_last_tok()
        if not last_tok is None :
            half_tok = MERGE_MAP[last_tok]
            if half_tok not in self.models_l_half :
                self.models_l_half[half_tok] = self.UseModel(self.vocab_size)
            self.models_l_half[half_tok].add_tok(tok_id) 

            if self.enable_global :
                if half_tok not in self.models_g_half :
                    self.models_g_half[half_tok] = self.UseModel(self.vocab_size)
                self.models_g_half[half_tok].add_tok(tok_id)
        
        self.sf.add_tok(tok_id)
        self.window.add(tok_id)
    
    def _get_draft_tok (self, window_tmp) :   # 对于每个阶，都优先看低一级的local 
        for order in range(self.sf.max_order, self.max_order, -1) :   # TODO: 目前 SF 只能处理 next-token-prediction 
            tok = self.sf.get_draft(order)
            if tok is not None :
                #print(tok)
                return tok, 0.9

        for suffix in window_tmp.get_suffixs() :
            len1 = len(suffix) - 1
            len2 = len1 - 1 if (len1 >= 2) else len1
            if len2 >= 0 :
                if suffix in self.models_l_orders[len2] : 
                    if isinstance(self.models_l_orders[len2][suffix], self.UseModel) :
                        return self.models_l_orders[len2][suffix].get_largest_tok()
                    else :
                        return self.models_l_orders[len2][suffix], 0.9
            if self.enable_global :
                if len1 >= 0:
                    if suffix in self.models_g_orders[len1] : 
                        if isinstance(self.models_g_orders[len1][suffix], self.UseModel) :
                            return self.models_g_orders[len1][suffix].get_largest_tok()
                        else :
                            return self.models_g_orders[len1][suffix], 0.9 
        
        last_tok = window_tmp.get_last_tok()
        if not last_tok is None :
            half_tok = MERGE_MAP[last_tok]
            if half_tok in self.models_l_half :
                return self.models_l_half[half_tok].get_largest_tok()
            if self.enable_global :
                if half_tok in self.models_g_half :
                    return self.models_g_half[half_tok].get_largest_tok()
        
        return None, 0.0

    def get_n_draft_toks (self, n_max_draft_toks, n_min_probability):
        window_tmp = self.window.clone()
        result = []
        chain_prob = 1.0
        for _ in range(n_max_draft_toks) :
            next_tok, prob = self._get_draft_tok(window_tmp)
            if next_tok is None: break # 任何上下文都找不到直方图 → 失败
            chain_prob *= prob
            if chain_prob < n_min_probability: break
            result.append(next_tok)
            window_tmp.add(next_tok)   # 模拟已经生成的 tok 进入上下文
        return result



'''
class ContextModels :
    def __init__ (self, vocab_size, model_type=None) :    # model_type={None, HistModel, MixModel}
        self.vocab_size = vocab_size
        self.model_type = model_type
        self.models = {}
    
    def clear (self) :
        self.models.clear()
    
    def add_tok (self, context, tok_id) :
        if self.model_type is None :
            self.models[context] = tok_id
        else :
            if not (context in self.models) :
                self.models[context] = self.model_type(self.vocab_size)
            self.models[context].add_tok(tok_id)
    
    def get_draft (self, context) :
        if not (context in self.models) :
            return None, 0.0
        elif self.model_type is None :
            return self.models[context], 0.9
        else :
            return self.models[context].get_largest_tok()




# 多阶优先模型 (Multi-Order-P, MOP2) ------------------------------------------------
class DraftMOP2 (DraftABC) :
    
    def __init__ (self, vocab_size, max_order, enable_global) :
        self.vocab_size = vocab_size
        self.max_order  = max_order
        self.window = NearWindow(max_order)
        self.models_local = [             # 多阶段统计模型，针对local，其中local阶要低一个
            ContextModels(
                vocab_size, 
                None if (order > 2) else MixModel  # order>1时，直接用单个符号，而不是直方图
            )
            for order in range(max_order+1)
        ]
        self.model_local_half = ContextModels(vocab_size, MixModel)
        if enable_global :
            self.models_global = [         # 多阶段统计模型，针对local，其中local阶要低一个
                ContextModels(
                    vocab_size, 
                    None if (order > 3) else MixModel  # order>2时，直接用单个符号，而不是直方图
                )
                for order in range(max_order+1)
            ]
            self.model_global_half = ContextModels(vocab_size, MixModel)
        else :
            self.models_global = None
            self.model_global_half = None

    def input_prefill_toks (self, tok_list) :
        self.window.clear()
        for d in self.models_local : d.clear()  # 对于新的请求，清空local 
        self.model_local_half.clear()
        for tok_id in tok_list :
            self.input_one_tok(tok_id)

    def input_one_tok (self, tok_id) :
        for suffix in self.window.get_suffixs() :
            order = len(suffix)
            self.models_local[order].add_tok(suffix, tok_id)
            if self.models_global is not None :
                self.models_global[order].add_tok(suffix, tok_id)
            if order == 1 :
                half_tok = MERGE_MAP[suffix[-1]]
                self.model_local_half.add_tok(half_tok, tok_id)
                if self.model_global_half is not None :
                    self.model_global_half.add_tok(half_tok, tok_id)
        self.window.add(tok_id)
    
    def _get_draft_tok_v1 (self, window_tmp) :   # 对于每个阶，都优先看local
        for suffix in window_tmp.get_suffixs() :
            order = len(suffix)
            (tok, prob) = self.models_local[order].get_draft(suffix)
            if not tok is None : return (tok, prob)
            if self.models_global is not None :
                (tok, prob) = self.models_global[order].get_draft(suffix)
                if not tok is None : return (tok, prob)
            if order == 1 :
                half_tok = MERGE_MAP[suffix[-1]]
                (tok, prob) = self.model_local_half.get_draft(half_tok)
                if not tok is None : return (tok, prob)
                if self.model_global_half is not None :
                    (tok, prob) = self.model_global_half.get_draft(half_tok)
                    if not tok is None : return (tok, prob)
        return None, 0.0
    
    def _get_draft_tok_v2 (self, window_tmp) :   # 对于每个阶，都优先看local
        for suffix in window_tmp.get_suffixs() :
            order = len(suffix)
            (tok, prob) = self.models_local[order].get_draft(suffix)
            if not tok is None : return (tok, prob)
            if order > 2 :
                (tok, prob) = self.models_local[order-1].get_draft(suffix[1:])
                if not tok is None : return (tok, prob)
            if self.models_global is not None :
                (tok, prob) = self.models_global[order].get_draft(suffix)
                if not tok is None : return (tok, prob)
            if order == 1 :
                half_tok = MERGE_MAP[suffix[-1]]
                (tok, prob) = self.model_local_half.get_draft(half_tok)
                if not tok is None : return (tok, prob)
                if self.model_global_half is not None :
                    (tok, prob) = self.model_global_half.get_draft(half_tok)
                    if not tok is None : return (tok, prob)
        return None, 0.0

    def get_n_draft_toks (self, n_max_draft_toks, n_min_probability):
        window_tmp = self.window.clone()
        result = []
        chain_prob = 1.0
        for _ in range(n_max_draft_toks) :
            next_tok, prob = self._get_draft_tok_v2(window_tmp)
            if next_tok is None: break # 任何上下文都找不到直方图 → 失败
            chain_prob *= prob
            if chain_prob < n_min_probability: break
            result.append(next_tok)
            window_tmp.add(next_tok)   # 模拟已经生成的 tok 进入上下文
        return result
'''
