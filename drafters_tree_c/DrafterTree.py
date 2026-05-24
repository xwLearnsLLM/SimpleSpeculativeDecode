from DraftABC import DraftABC

from typing import List, Union, Sequence
import numpy as np

import TreeDrafterPybind


class DraftTree (DraftABC) :
    def __init__ (self, max_depth_g=7, max_depth_l=1) :
        self._drafter = TreeDrafterPybind.TreeDrafter(max_depth_g, max_depth_l)
    
    def input_prefill_toks (self, tok_seq) :
        if isinstance(tok_seq, (list, tuple)):
            tok_seq = np.array(tok_seq, dtype=np.int32)
        elif not isinstance(tok_seq, np.ndarray):
            raise TypeError("tok_seq must be list, tuple, or numpy array")
        if tok_seq.dtype != np.int32:
            tok_seq = tok_seq.astype(np.int32)
        self._drafter.new_request(tok_seq)
    
    def input_one_tok (self, tok_id) :
        self._drafter.add_tok(tok_id)
    
    def get_n_draft_toks (self, n_max_draft_toks) :
        tok = self._drafter.predict()
        if tok >= 0 :
            return [tok,]
        else :
            return []

