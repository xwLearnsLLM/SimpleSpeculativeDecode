import json
import sys

def extract_prompts_and_answers(jsonl_file, output_file):
    """
    从JSONL文件中提取prompt和answer，并写入TXT文件。
    
    参数:
        jsonl_file: 输入的JSONL文件路径
        output_file: 输出的TXT文件路径
    
    输出格式:
        prompt1
        answer1
        prompt2
        answer2
        ...
    """
    with open(jsonl_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        line_num = 0
        for line in f_in:
            line_num += 1
            # 跳过空行
            if not line.strip():
                continue
                
            try:
                # 解析JSON
                data = json.loads(line)
                
                # 提取prompt：优先使用'prompt'字段，如果不存在则使用'input'字段
                prompt = data.get('prompt', data.get('context', ''))
                
                # 提取answers数组的第0个元素
                answers = data.get('answers', [])
                answer = answers[0] if answers else ''

                prompt = prompt.replace('\r\n', '\\n')
                prompt = prompt.replace('\n', '\\n')
                prompt = prompt.replace('\r', '\\r')
                answer = answer.replace('\r\n', '\\n')
                answer = answer.replace('\n', '\\n')
                answer = answer.replace('\r', '\\r')
                
                # 写入文件（每行后自动添加换行符）
                f_out.write(prompt + '\n')
                f_out.write(answer + '\n')
                
            except json.JSONDecodeError as e:
                print(f"警告: 跳过第{line_num}行（JSON解析错误）: {e}", file=sys.stderr)
                continue
            except Exception as e:
                print(f"警告: 跳过第{line_num}行（未知错误）: {e}", file=sys.stderr)
                continue

# 使用示例
if __name__ == '__main__':
    # 替换为你的实际文件名
    input_jsonl = 'longbench/gov_report.jsonl'  # 输入的JSONL文件
    output_txt  = 'govreport.txt'   # 输出的TXT文件
    
    extract_prompts_and_answers(input_jsonl, output_txt)
    print(f"提取完成！结果已保存到 {output_txt}")
