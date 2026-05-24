
import sys
import argparse      # 命令行参数解析
import json
import numpy as np
from transformers import AutoTokenizer



class HistModel :
    def __init__ (self, vocab_size, reset_thresh) :
        self.reset_thresh = reset_thresh
        self.hist_sum     = 0
        self.hist         = np.zeros([vocab_size], dtype=np.uint64)
    
    def add_tok (self, tok_id) :
        self.hist_sum     += 1
        self.hist[tok_id] += 1
        if self.hist_sum >= self.reset_thresh :   # 如果最频繁的token的频率大于某个阈值，把所有hist除以2
            self.hist >>= 1
            self.hist_sum = self.hist.sum()
    
    def get_hist (self) :
        return self.hist
    
    def get_prob_of_tok (self, tok) :
        if self.hist_sum > 0 :
            hist = self.get_hist()
            return hist[tok] / self.hist_sum
        else :
            return 0.0
    
    def sum (self) :
        return self.hist_sum



class NearModel :
    def __init__ (self, vocab_size, near_count=3) :
        self.vocab_size= vocab_size
        self.cursor    = 0
        self.near_toks = [-1] * near_count
    
    def add_tok (self, tok_id) :
        self.near_toks[self.cursor] = tok_id
        self.cursor += 1
        self.cursor %= len(self.near_toks)

    def get_hist (self) :
        hist = np.zeros([self.vocab_size], dtype=np.uint64)
        for tok in self.near_toks :
            if tok >= 0 :
                hist[tok] += 1
        return hist
    
    def get_prob_of_tok (self, tok) :
        count = 0
        nz_count = 0
        for t in self.near_toks :
            if t == tok :
                count += 1
            if t >= 0 :
                nz_count += 1
        if nz_count > 0 :
            return count / nz_count
        else :
            return 0.0
    
    def sum (self) :
        nz_count = 0
        for tok in self.near_toks :
            if tok >= 0 :
                nz_count += 1
        return nz_count



# HistModel 和 NearModel 的混合模型 ------------------------------------------------
class MixedModel :
    def __init__ (self, vocab_size, reset_thresh, learning_rate=0.02) :
        self.learning_rate = learning_rate
        self.hmodel = HistModel(vocab_size, reset_thresh)
        self.nmodel = NearModel(vocab_size)
        self.hweight = 0.5
        self.nweight = 0.5
    
    def _get_probs (self, tok_id) :
        h_prob = self.hmodel.get_prob_of_tok(tok_id)
        n_prob = self.nmodel.get_prob_of_tok(tok_id)
        mix_prob = (self.hweight * h_prob + self.nweight * n_prob) / (self.hweight + self.nweight)
        return h_prob, n_prob, mix_prob
    
    def add_tok (self, tok_id) :
        h_prob, n_prob, mix_prob = self._get_probs(tok_id)
        if h_prob > mix_prob : self.hweight += self.learning_rate
        else                 : self.hweight -= self.learning_rate
        if n_prob > mix_prob : self.nweight += self.learning_rate
        else                 : self.nweight -= self.learning_rate
        self.hweight = max(min(self.hweight, 1.0), 0.1)
        self.nweight = max(min(self.nweight, 1.0), 0.1)
        self.hmodel.add_tok(tok_id)
        self.nmodel.add_tok(tok_id)

    def get_hist (self) :
        hist_h = self.hmodel.get_hist()
        hist_n = self.nmodel.get_hist()
        sum_h = self.hmodel.sum()
        sum_n = self.nmodel.sum()
        if sum_n > 0 :
            hist_n *= sum_h 
            hist_n //= sum_n 
            w_n = int(self.nweight * 256)
            w_h = int(self.hweight * 256)
            return ((hist_h * w_h) + (hist_n * w_n)) // (w_h + w_n)
        else :
            return hist_h
    
    def get_prob_of_tok (self, tok_id) :
        return self.get_probs(tok_id)[-1]



class NgramHistModel () :
    @staticmethod
    def get_suffix (near_toks, max_order) :
        suffixs = []
        for order in range(max_order, 0, -1) :
            if len(near_toks) >= order :
                suffixs.append( tuple(near_toks[-order:]) )
        return suffixs

    def __init__ (self, vocab_size, reset_thresh=60000, max_order=6) :
        self.vocab_size   = vocab_size
        self.reset_thresh = reset_thresh
        self.max_order    = max_order
        self.hists_dict   = [{} for _ in range(max_order+1)]
    
    def get_mixed_hist (self, near_toks) :
        mixed_hist = np.zeros([self.vocab_size], dtype=np.uint64)
        for suffix in NgramHistModel.get_suffix(near_toks, self.max_order) :
            order = len(suffix)
            if suffix in self.hists_dict[order] :
                hist = self.hists_dict[order][suffix].get_hist()
                mixed_hist += (hist << ((order - 1) * 3))                     # 给高阶模型很高的权重
        return  mixed_hist
    
    def add_tok (self, near_toks, tok_id) :
        for suffix in NgramHistModel.get_suffix(near_toks, self.max_order) :
            order = len(suffix)
            if suffix not in self.hists_dict[order] :
                if False :
                #if order > 1 :
                    new_model = MixedModel(self.vocab_size, self.reset_thresh)
                else :
                    new_model = HistModel (self.vocab_size, self.reset_thresh)
                self.hists_dict[order][suffix] = new_model
            self.hists_dict[order][suffix].add_tok(tok_id) 



class BatchDrafter () :
    def __init__ (self, vocab_size) :
        self.globalHist = NgramHistModel(vocab_size)
        self.requests_meta = {}                           # request_id -> (token_ids, Hist)
    
    def start_request (self, request_id, prompt_tok_sequence) :    # prompt_ids是个list，里面是prefill的token序列
        assert (request_id not in self.requests_meta), f'request_id={request_id} is already a working request, start_request failed.'
        self.requests_meta[request_id] = ([], NgramHistModel(self.globalHist.vocab_size) )
        for tok_id in prompt_tok_sequence :
            self.add_tok(request_id, tok_id)
    
    def stop_request (self, request_id) :
        assert (request_id in self.requests_meta), f'request_id={request_id} not a working request, stop_request failed.'
        del self.requests_meta[request_id]
    
    def add_tok (self, request_id, tok_id) :
        assert (request_id in self.requests_meta), f'request_id={request_id} is already a working request, start_request failed.'
        tok_sequence, localHist = self.requests_meta[request_id]
        localHist.add_tok(tok_sequence, tok_id)         # 新token加入局部hist
        self.globalHist.add_tok(tok_sequence, tok_id)   # 新 token 加入全局hist
        tok_sequence.append(tok_id)                     # 把新 token 追加进去，会直接影响到 self.requests_meta[request_id] 里的 
    
    def get_draft_for_all_requests (self, draft_budget:int) :
        spec_result = {request_id:[]  for request_id in self.requests_meta}
        chain_probs = {request_id:1.0 for request_id in self.requests_meta}

        for _ in range(draft_budget) :
            best_prob     = 0.0
            best_req_id   = -1
            best_spec_tok = -1

            for (request_id, spec_tok_ids) in spec_result.items() :   # 贪心：遍历所有请求，找出一个 prob 最大的去投机

                tok_sequence, localHist = self.requests_meta[request_id]
                tok_and_spec_sequence = tok_sequence + spec_tok_ids

                lhist = localHist.get_mixed_hist(tok_and_spec_sequence)
                ghist = self.globalHist.get_mixed_hist(tok_and_spec_sequence)
                lghist = lhist + ghist

                spec_tok = np.argmax(lghist)
                spec_prob = lghist[spec_tok] / (lghist.sum() + 0.1)
                spec_prob *= chain_probs[request_id]

                if  best_prob < spec_prob :
                    best_prob = spec_prob
                    best_req_id   = request_id
                    best_spec_tok = spec_tok
                
            if best_prob > 0.01 : 
                assert best_req_id >= 0 and best_spec_tok >= 0
                spec_result[best_req_id].append(best_spec_tok)
                chain_probs[best_req_id] = best_prob
            else :
                break
        
        return spec_result
    
    def get_draft_for_all_requests_v2 (self, draft_budget:int) :
        spec_result = {request_id:[]  for request_id in self.requests_meta}
        chain_probs = {request_id:1.0 for request_id in self.requests_meta}

        for _ in range(draft_budget) :
            best_evidence = 0.0
            best_prob     = 0.0
            best_req_id   = -1
            best_spec_tok = -1

            for (request_id, spec_tok_ids) in spec_result.items() :   # 贪心：遍历所有请求，找出一个 evidence 最大的去投机

                tok_sequence, localHist = self.requests_meta[request_id]
                tok_and_spec_sequence = tok_sequence + spec_tok_ids

                lhist  = localHist.get_mixed_hist(tok_and_spec_sequence)
                ghist  = self.globalHist.get_mixed_hist(tok_and_spec_sequence)
                lghist = lhist + ghist

                spec_tok      = np.argmax(lghist)
                spec_prob     = lghist[spec_tok] / (lghist.sum() + 0.1)
                spec_prob    *= chain_probs[request_id]
                spec_evidence = spec_prob * np.log(lghist[spec_tok] + 1.0)

                if  best_evidence < spec_evidence :
                    best_evidence = spec_evidence
                    best_prob     = spec_prob
                    best_req_id   = request_id
                    best_spec_tok = spec_tok
                
            if best_evidence > 0.01 : 
                assert best_req_id >= 0 and best_spec_tok >= 0
                spec_result[best_req_id].append(best_spec_tok)
                chain_probs[best_req_id] = best_prob
            else :
                break
        
        return spec_result
    
    def get_draft_for_each_requests (self, draft_budget:int) :
        spec_result = {request_id:[]  for request_id in self.requests_meta}
        disable_requests = set()
        total_spec = 0

        while total_spec < draft_budget :
            if len(disable_requests) == len(spec_result) : break

            for (request_id, spec_tok_ids) in spec_result.items() :
                if request_id not in disable_requests :

                    tok_sequence, localHist = self.requests_meta[request_id]
                    tok_and_spec_sequence = tok_sequence + spec_tok_ids

                    lhist = localHist.get_mixed_hist(tok_and_spec_sequence)
                    ghist = self.globalHist.get_mixed_hist(tok_and_spec_sequence)
                    lghist = lhist + ghist

                    spec_tok = np.argmax(lghist)
                    evidence = lghist[spec_tok]
                    if evidence <= 2 :
                        disable_requests.add(request_id)
                    else :
                        spec_tok_ids.append(spec_tok)
                        total_spec += 1
                        if total_spec >= draft_budget : break
        
        return spec_result







# 从 jsonl 文件中读取 prompt (prefill) 和 response (decode)。 返回格式如下：
#    [('prefill1', 'decode1'),
#     ('prefill2', 'decode2'),
#     ('prefill3', 'decode3'),
#     ...
#     ('prefilln', 'decoden')]
def read_prompt_and_response_from_jsonl (file_path) :
    request_id = 0
    data = []
    with open(file_path, 'rt', encoding='utf-8') as fp :
        for line in fp.readlines() :
            line = line.strip()
            if not line:  continue  # 跳过空行
            json_record = json.loads(line)
            data.append((request_id, json_record['prompt'], json_record['response']))
            request_id += 1
    return data



# ==================================================
#  简单的投机解码模拟 & 统计
# ==================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", "-m", type=str, help="Path to the model (only use the tokenizer)")
    parser.add_argument("--jsonl_path", "-d", type=str, help="Path to the dataset file")
    parser.add_argument("--train_count"     , type=int, default=0)
    parser.add_argument("--batch_size", "-b", type=int, default=8)
    parser.add_argument("--tok_budget", "-t", type=int, default=32)
    parser.add_argument("--strategy"  , "-s", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    dataset = read_prompt_and_response_from_jsonl(args.jsonl_path)

    args.train_count = min(args.train_count, len(dataset)-1)

    if args.train_count > 0 :
        train_dataset, dataset = dataset[:args.train_count], dataset[args.train_count:] # 划分训练集和测试集
    else :
        train_dataset = []

    print(f'\ntokenizer_vocab_size={tokenizer.vocab_size}, dataset={args.jsonl_path} ({len(train_dataset)} train, {len(dataset)} test), batch={args.batch_size}, tok_budget={args.tok_budget}, strategy{args.strategy} ====================')

    assert args.tok_budget > args.batch_size

    drafter = BatchDrafter(tokenizer.vocab_size)


    # 训练 --------------
    for (request_id, prompt, response) in train_dataset :
        prefill_toks = list(tokenizer.encode(prompt, add_special_tokens=False))
        decode_toks  = list(tokenizer.encode(response, add_special_tokens=False))

        if len(prefill_toks) > 0 and len(decode_toks) > 0 :
            print(f'train the draft model by train_request_id = {request_id}')
            drafter.start_request(request_id, prefill_toks+decode_toks)
            drafter.stop_request(request_id)


    # 启动请求 --------------
    unhandled_request_list = [
        (request_id, 
         list(tokenizer.encode(prompt  , add_special_tokens=False)),
         list(tokenizer.encode(response, add_special_tokens=False)),)
        for (request_id, prompt, response) in dataset
    ]
    groundtruth_decode_toks_list = {}

    decode_step, total_draft, total_acc = 0, 0, 0

    # 模拟 batch decode 过程 --------------
    while len(groundtruth_decode_toks_list) > 0 or len(unhandled_request_list) > 0 :                                 # 还有请求没decode完

        while len(groundtruth_decode_toks_list) < args.batch_size and len(unhandled_request_list) > 0 :
            (request_id, prefill_toks, decode_toks) = unhandled_request_list.pop()
            drafter.start_request(request_id, prefill_toks)
            groundtruth_decode_toks_list[request_id] = decode_toks
            print(f'add request {request_id}')

        count_draft, count_acc = 0, 0
        
        if   args.strategy == 0 :
            draft_result = drafter.get_draft_for_each_requests  (draft_budget = args.tok_budget - len(groundtruth_decode_toks_list))
        elif args.strategy == 1 :
            draft_result = drafter.get_draft_for_all_requests   (draft_budget = args.tok_budget - len(groundtruth_decode_toks_list))
        elif args.strategy == 2 :
            draft_result = drafter.get_draft_for_all_requests_v2(draft_budget = args.tok_budget - len(groundtruth_decode_toks_list))
        else :
            assert False

        for (request_id, draft_toks) in draft_result.items() :                    # 遍历每个请求
            groundtruth_decode_toks = groundtruth_decode_toks_list[request_id]

            count_draft += len(draft_toks)
            acc_toks = []

            while len(draft_toks)>0 and len(groundtruth_decode_toks)>0 and draft_toks[0]==groundtruth_decode_toks[0] :
                draft_toks.pop(0)
                tok_id = groundtruth_decode_toks.pop(0)
                drafter.add_tok(request_id, tok_id)
                acc_toks.append(tok_id)
            
            count_acc += len(acc_toks)
            
            if len(groundtruth_decode_toks) > 0 :         # 末尾猜测失败的token
                tok_id = groundtruth_decode_toks.pop(0)
                drafter.add_tok(request_id, tok_id)
            
            if len(groundtruth_decode_toks) <= 0 :      # 请求结束（没有token待decode了）
                drafter.stop_request(request_id)
                del groundtruth_decode_toks_list[request_id]
        
        total_draft += count_draft
        total_acc   += count_acc
        decode_step += 1
        
        print(f'unhandled_req={len(unhandled_request_list)}, active_req={len(groundtruth_decode_toks_list)}, step={decode_step}, draft={count_draft}, acc={count_acc}, total_draft={total_draft}, total_acc={total_acc}, acc_rate={total_acc/(total_draft+0.001)*100:.2f} %')