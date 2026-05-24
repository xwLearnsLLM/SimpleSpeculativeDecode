
import json


##########################################################################################################
# load_prompt_and_response 函数
# 功能：从 txt 或者 jsonl 中读取 prompt (prefill) 和 response (decode)
#
#    如果是 txt ，格式为第一行是prompt1，第二行是response1，第三行是prompt2，第四行是response2，……。例如：
#       prompt1
#       response1
#       prompt2
#       response2
#       prompt3
#       response3
#       ...
#
#    如果是 jsonl ,格式为：
#       {"prompt": "prompt1", "response": "response1"}
#       {"prompt": "prompt2", "response": "response2"}
#       {"prompt": "prompt3", "response": "response3"}
#       ...
#       {"prompt": "promptN", "response": "responseN"}
#
#    函数返回格式如下,返回一个list，list中每项是个二元组：
#      [('prompt1', 'response1'),
#       ('prompt2', 'response2'),
#       ...
#       ('promptN', 'responseN')]
#
##########################################################################################################
def load_prompt_and_response (file_path):
    if   file_path.endswith('.txt')   : is_txt = True
    elif file_path.endswith('.jsonl') : is_txt = False
    else                              : assert False
    data = []
    with open(file_path, 'rt', encoding='utf-8') as fp :
        flip = False
        for line in fp.readlines() :
            line = line.strip()
            if not line:  continue  # 跳过空行 
            if is_txt :
                if not flip :
                    last_line = line
                else :
                    data.append((last_line, line))
                flip = not flip
            else :
                json_record = json.loads(line)
                data.append((json_record['prompt'], json_record['response']))
    return data
