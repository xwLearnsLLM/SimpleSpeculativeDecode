import abc


class DraftABC (abc.ABC) :
    @abc.abstractmethod
    def input_prefill_toks (self, tok_list) :
        pass
    
    @abc.abstractmethod
    def input_one_tok (self, tok_id) :
        pass
    
    @abc.abstractmethod
    def get_n_draft_toks (self, n_max_draft_toks) :
        return []
