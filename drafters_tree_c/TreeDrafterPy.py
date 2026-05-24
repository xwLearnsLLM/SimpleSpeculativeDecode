from typing import List, Union, Sequence
import numpy as np

import TreeDrafterPybind


class TreeDrafter :
    
    def __init__(self, max_depth_g: int, max_depth_l: int):
        self._drafter = TreeDrafterPybind.TreeDrafter(max_depth_g, max_depth_l)
    
    def new_request(self, tok_seq: Union[Sequence[int], np.ndarray]):
        if isinstance(tok_seq, (list, tuple)):
            tok_seq = np.array(tok_seq, dtype=np.int32)
        elif not isinstance(tok_seq, np.ndarray):
            raise TypeError("tok_seq must be list, tuple, or numpy array")
        
        if tok_seq.dtype != np.int32:
            tok_seq = tok_seq.astype(np.int32)
        
        self._drafter.new_request(tok_seq)
    
    def add_tok(self, tok: int):
        self._drafter.add_tok(tok)
    
    def predict(self) -> int:
        return self._drafter.predict()
