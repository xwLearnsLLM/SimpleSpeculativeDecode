


# 直方图统计模型 (长期模型) ------------------------------------------------
class HistModelSlow :
    def __init__ (self, vocab_size, normalize_thresh=256) :
        self.normalize_thresh = normalize_thresh
        self.hist_sum  = 0
        self.hist      = [0] * vocab_size
        self.order2tok = list(range(vocab_size)) 
        self.tok2order = list(range(vocab_size)) 
    
    def get_prob_of_tok (self, tok_id) :
        return self.hist[tok_id] / (self.hist_sum + 0.01)
    
    def add_tok (self, tok_id) :
        self.hist_sum     += 1
        self.hist[tok_id] += 1
        curr_h = self.hist[tok_id]

        # 更新的tok排序往前
        while True :
            curr_order = self.tok2order[tok_id]
            
            # 当前的tok的排序已经是第一个了
            if curr_order <= 0 :                    
                break

            left_order = curr_order - 1
            left_tok_id= self.order2tok[left_order]
            left_h     = self.hist[left_tok_id]

            # 左边的 hist 值更大
            if left_h > curr_h :                    
                break
            
            # 交换顺序
            self.tok2order[tok_id]      -= 1    # 当前tok排序前移
            self.tok2order[left_tok_id] += 1    # 左边的tok排序后移
            self.order2tok[curr_order]   = left_tok_id
            self.order2tok[left_order]   = tok_id
        
        # 如果最频繁的tok的频率大于某个阈值，把所有hist除以2
        if self.hist[self.order2tok[0]] > self.normalize_thresh :
            for tok_for_all in range(len(self.hist)) :
                self.hist[tok_for_all] //= 2
            self.hist_sum = sum(self.hist)

    def get_largest_tok (self, order=0) :
        tok = self.order2tok[order]
        return tok, self.get_prob_of_tok(tok)
    
    def print_status (self) :
        for order in range(len(self.hist)) :
            tok = self.order2tok[order]
            print(f'  order{order}, tok={tok}, h={self.hist[tok]}')