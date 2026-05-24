import torch
import transformers
from copy import deepcopy



class DrafterQwen :
    def __init__(self, model_path) :
        self.model = transformers.Qwen2ForCausalLM.from_pretrained(model_path, attn_implementation="sdpa", trust_remote_code=True, torch_dtype=torch.float32, device_map='auto')
        self.model.eval()

    def input_prefill_n_tokens (self, token_list) :
        self.token_ids = torch.tensor([token_list,])

    def input_one_token (self, tok_id) :
        self.token_ids = torch.cat([self.token_ids, torch.tensor([[tok_id,]])], dim=1)

    def generate_next_n_draft_tokens (self, n_max_draft_tokens=4) :
        result = []
        token_ids_tmp = self.token_ids.clone()
        for i in range(n_max_draft_tokens) :
            with torch.no_grad() :
                print(f'token length = {token_ids_tmp.shape[-1]}')
                model_out = self.model.forward(token_ids_tmp, use_cache=False)
                pred_logits = model_out.logits[0, -1, :]
                pred_tok = torch.argmax(pred_logits).item()
            result.append(pred_tok)
            token_ids_tmp = torch.cat([token_ids_tmp, torch.tensor([[pred_tok,]])], dim=-1)
        return result
