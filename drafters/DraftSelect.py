from DraftABC    import DraftABC
from DraftPLD    import DraftPLD
from DraftMOMHN  import DraftMOMHN
from DraftMOP    import DraftMOP
from DraftSuffix import DraftSuffix
from DraftTree   import DraftTree


class DraftSelect (DraftABC) :
    def __init__ (self, draft_type, vocab_size, enable_global) :
        self.info_string = f"Drafter{draft_type:6s}_{'Global' if enable_global else 'Local '}, {vocab_size}T"
        self.draft_type = draft_type
        if   draft_type == 'PLD'   : self.drafter = DraftPLD   (max_match_len=7, min_match_len=1)
        elif draft_type == 'MOMHN' : self.drafter = DraftMOMHN (vocab_size=vocab_size, max_order=6, enable_global=enable_global)
        elif draft_type == 'MOP'   : self.drafter = DraftMOP   (vocab_size=vocab_size, max_order=3, enable_global=enable_global)
        #elif draft_type == 'MOP2'  : self.drafter = DraftMOP2  (vocab_size=vocab_size, max_order=6, enable_global=enable_global)
        elif draft_type == 'Suffix': self.drafter = DraftSuffix(spec_factor=2.0                   , enable_global=enable_global)
        elif draft_type == 'Tree'  : self.drafter = DraftTree  (max_depth_g=8, max_depth_l=8)
        else : assert False
    
    def input_prefill_toks (self, tok_list) :
        self.drafter.input_prefill_toks(tok_list)
    
    def input_one_tok (self, tok_id) :
        self.drafter.input_one_tok(tok_id)
    
    def get_n_draft_toks (self, n_max_draft_toks) :
        if   self.draft_type == 'PLD'    : return self.drafter.get_n_draft_toks(n_max_draft_toks=n_max_draft_toks)
        elif self.draft_type == 'MOMHN'  : return self.drafter.get_n_draft_toks(n_max_draft_toks=n_max_draft_toks, n_min_probability=0.0)
        elif self.draft_type == 'MOP'    : return self.drafter.get_n_draft_toks(n_max_draft_toks=n_max_draft_toks, n_min_probability=0.0)
        #elif self.draft_type == 'MOP2'   : return self.drafter.get_n_draft_toks(n_max_draft_toks=n_max_draft_toks, n_min_probability=0.0)
        elif self.draft_type == 'Suffix' : return self.drafter.get_n_draft_toks(n_max_draft_toks=n_max_draft_toks)
        elif self.draft_type == 'Tree'   : return self.drafter.get_n_draft_toks(n_max_draft_toks=n_max_draft_toks)
        else : assert False


#结果：
#dataset=../dataset/govreport.txt, N_MAX_TOKS=1, N_MAX_REQUEST_COUNT=39
#DrafterSuffix_Global, 151643T, 39 reqs, P:D=408892:28180, 19616 steps, acc/draft = 0.4369 / 0.9537 = 0.4576
#DrafterMOP   _Global, 151643T, 39 reqs, P:D=408892:28180, 19415 steps, acc/draft = 0.4520 / 0.9957 = 0.4535
