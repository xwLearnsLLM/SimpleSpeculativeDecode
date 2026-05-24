from DraftABC    import DraftABC
from DraftPLD    import DraftPLD
from DraftMOMHN  import DraftMOMHN
from DraftSuffix import DraftSuffix


class DraftMix (DraftABC) :
    def __init__(self, vocab_size) :
        self.model1 = DraftPLD()
        self.model2 = DraftMOMHN(vocab_size, max_order=4)
        self.model3 = DraftMOMHN(vocab_size, max_order=5)
        self.model4 = DraftSuffix(spec_factor=2.0)

    def input_prefill_toks(self, tok_list):
        self.model2 = DraftMOMHN(self.model2.vocab_size, self.model2.max_order)
        self.model1.input_prefill_toks(tok_list)
        self.model2.input_prefill_toks(tok_list)
        self.model3.input_prefill_toks(tok_list)
        self.model4.input_prefill_toks(tok_list)
        self.c1, self.c2, self.c3, self.c4 = 0, 0, 0, 0

    def input_one_tok (self, tok_id) :
        tok1 = self.model1.get_n_draft_toks(n_max_draft_toks=1)
        tok2 = self.model2.get_n_draft_toks(n_max_draft_toks=1)
        tok3 = self.model3.get_n_draft_toks(n_max_draft_toks=1)
        tok4 = self.model4.get_n_draft_toks(n_max_draft_toks=1)
        if len(tok1) > 0 : self.c1 += (tok1[0] == tok_id)
        if len(tok2) > 0 : self.c2 += (tok2[0] == tok_id)
        if len(tok3) > 0 : self.c3 += (tok3[0] == tok_id)
        if len(tok4) > 0 : self.c4 += (tok4[0] == tok_id)
        self.model1.input_one_tok(tok_id)
        self.model2.input_one_tok(tok_id)
        self.model3.input_one_tok(tok_id)
        self.model4.input_one_tok(tok_id)

    def get_n_draft_toks (self, n_max_draft_toks, n_min_probability) :
        if   self.c1 > self.c2 and self.c1 > self.c3 and self.c1 > self.c4 : return self.model1.get_n_draft_toks(n_max_draft_toks)
        elif self.c2 > self.c3 and self.c2 > self.c4                       : return self.model2.get_n_draft_toks(n_max_draft_toks, n_min_probability)
        elif self.c3 > self.c4                                             : return self.model3.get_n_draft_toks(n_max_draft_toks, n_min_probability)
        else                                                               : return self.model4.get_n_draft_toks(n_max_draft_toks)



