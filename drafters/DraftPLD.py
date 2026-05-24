from DraftABC import DraftABC


class DraftPLD (DraftABC) :
    def __init__ (self, max_match_len=7, min_match_len=1) :
        self.max_match_len = max_match_len 
        self.min_match_len = min_match_len 
        self.max_past_len  = 32768
        self.near_toks = []
        self.past_toks = []
    
    def input_prefill_toks (self, tok_list) :
        self.near_toks.clear()
        self.near_toks.extend(tok_list)
        self.past_toks.extend(tok_list)
        if len(self.near_toks) > self.max_match_len : self.near_toks[:-self.max_match_len] = []
        if len(self.past_toks) > self.max_past_len  : self.past_toks[:-self.max_past_len]  = []
    
    def input_one_tok (self, tok_id) :
        self.near_toks.append(tok_id)
        self.past_toks.append(tok_id)
        if len(self.near_toks) > self.max_match_len : self.near_toks.pop(0)
        if len(self.past_toks) > self.max_past_len  : self.past_toks.pop(0)
    
    def _get_near_suffixs (self) :
        suffixs = []
        for n in range(len(self.near_toks), self.min_match_len-1, -1) :
            suffixs.append(self.near_toks[-n:])
        return suffixs
    
    def _get_match_pos (self) :
        if len(self.past_toks) > self.min_match_len :
            for suffix in self._get_near_suffixs() :
                for i in range(len(self.past_toks)-1, len(suffix), -1) :
                    if suffix == self.past_toks[i-len(suffix):i] :
                        return i
        return None
    
    def get_n_draft_toks (self, n_max_draft_toks) :
        pos = self._get_match_pos()
        if pos is None :
            return []
        else :
            result = self.past_toks[pos:]
            if len(result) > n_max_draft_toks :
                result = result[:n_max_draft_toks]
            return result

