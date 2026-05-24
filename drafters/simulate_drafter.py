
import argparse      # 命令行参数解析
import tqdm          # 进度条
from transformers import AutoTokenizer

from load_prompt_and_response import load_prompt_and_response
from DraftSelect import DraftSelect


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path"     , "-m", type=str, help="Path to the model (only use the tokenizer)")
    parser.add_argument("--dataset_path"   , "-d", type=str, help="Path to the dataset file")
    parser.add_argument("--global_drafter" , "-g", type=int, help="use a global drafter across all request-response pairs")
    parser.add_argument("--drafter_type"   , "-t", type=str, help="use which version of drafter?")
    parser.add_argument("--n_draft_max"    , "-n", type=int, help="max number of draft toks per decode")
    parser.add_argument("--test_count"     , "-c", type=int, default=0)
    args = parser.parse_args()

    dataset = load_prompt_and_response(args.dataset_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    dataset = [(tokenizer.encode(prompt  , add_special_tokens=False),
                tokenizer.encode(response, add_special_tokens=False))
                for (prompt, response) in dataset ]

    drafter = DraftSelect(args.drafter_type, vocab_size=tokenizer.vocab_size, enable_global=args.global_drafter)  # (如果是全局模式，drafter只在这里初始化一次，每次不清空drafter)

    request_count = 0
    total_prefill = 0
    total_decode = 0
    total_steps = 0
    total_drafted = 0
    total_accepted = 0
    max_drafted = 0

    for (request_id, (prefill_toks, response_toks)) in tqdm.tqdm(enumerate(dataset), desc='simulating spec decoding', disable=True) :
        
        if args.test_count > 0 and request_id >= args.test_count : break # 超过测试限制数量就跳出

        drafter.input_prefill_toks(prefill_toks)       # 预填充（reset_request 在内部已经清空 past_seen_toks）

        request_count += 1
        total_prefill += len(prefill_toks)
        total_decode  += len(response_toks)
        
        acc_lens = []

        idx = 0                                                # 指向 response_toks 的指针
        while idx < len(response_toks) :                       # 投机解码主循环
            draft = drafter.get_n_draft_toks(args.n_draft_max) # 生成一链草稿

            total_steps += 1
            total_drafted += len(draft) 
            max_drafted = max(max_drafted, len(draft)) 

            next_groundtruth_toks = response_toks[idx:]

            # 与真实 tok 逐一比较，接受匹配的
            j = 0
            while j < len(draft) and idx < len(response_toks):
                draft_tok = draft[j]
                if draft_tok == response_toks[idx]:
                    drafter.input_one_tok(draft_tok)  # 接受：把该 tok 加入 Drafter 的真实历史
                    idx += 1
                    j += 1
                    total_accepted += 1
                else:
                    break    # 第一个不匹配即停止
            
            acc_lens.append(j)
            
            if idx < len(response_toks):                    # 本轮必然还会产生一个目标 tok（即 speculative decoding 中的修正 tok）
                drafter.input_one_tok(response_toks[idx])   # 目标 tok = 真实的下一个 tok
                idx += 1

    # -------------------- 整体统计 --------------------
    avg_draft_len  = total_drafted  / total_steps if total_steps else 0.0
    avg_accept_len = total_accepted / total_steps if total_steps else 0.0
    
    print(f"{drafter.info_string}, {request_count} reqs, P:D={total_prefill}:{total_decode}, {total_steps} steps, acc/draft = {avg_accept_len:.4f} / {avg_draft_len:.4f} = {avg_accept_len/(avg_draft_len+0.001):.4f}")


