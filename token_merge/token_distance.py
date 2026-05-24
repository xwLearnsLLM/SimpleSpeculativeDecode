import torch
import argparse
from safetensors import safe_open
from transformers import AutoTokenizer
from pathlib import Path


def load_embedding_matrix(model_path: str, device):
    """
    从safetensors文件加载embedding矩阵
    Qwen2模型的embedding权重通常命名为 'model.embed_tokens.weight'
    """

    model_path = Path(model_path)
    
    # 查找safetensors文件
    safetensor_files = list(model_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"未在 {model_path} 中找到 .safetensors 文件")
    
    embedding_weights = None
    for file in safetensor_files:
        with safe_open(file, framework="pt", device=device) as f:
            if "model.embed_tokens.weight" in f.keys():
                embedding_weights = f.get_tensor("model.embed_tokens.weight")
                break
    
    if embedding_weights is None:
        raise KeyError("未找到embedding权重 'model.embed_tokens.weight'，请检查模型文件")
    
    return embedding_weights


def calculate_cosine_similarity(query_vector: torch.Tensor, embeddings: torch.Tensor):
    """
    计算query_vector与所有embeddings的余弦相似度
    query_vector: shape [embedding_dim]
    embeddings: shape [vocab_size, embedding_dim]
    """
    # L2归一化
    query_norm = query_vector / query_vector.norm(dim=-1, keepdim=True)
    embeddings_norm = embeddings / embeddings.norm(dim=-1, keepdim=True)
    
    # 余弦相似度 = 归一化向量的点积
    similarities = torch.matmul(embeddings_norm, query_norm)
    
    return similarities


def find_similar_tokens(model_path: str, query_token_id: int, top_k: int = 50, device: str = "cpu"):
    """
    主函数：查找与指定token最相似的其他token
    """
    # 1. 加载分词器
    print("正在加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=True
    )
    
    vocab_size = len(tokenizer)
    print(f"词汇表大小: {vocab_size}")
    
    # 2. 加载embedding矩阵
    print("正在加载embedding矩阵...")
    embeddings = load_embedding_matrix(model_path, device)
    print(f"Embedding矩阵形状: {embeddings.shape}")
    
    # 验证维度
    if embeddings.shape[0] != vocab_size:
        print(f"⚠️ 警告: embedding行数({embeddings.shape[0]})与词汇表大小({vocab_size})不一致")
    
    # 3. 检查query_token_id是否有效
    if query_token_id < 0 or query_token_id >= embeddings.shape[0]:
        raise ValueError(f"token_id {query_token_id} 超出范围 [0, {embeddings.shape[0]-1}]")
    
    # 4. 获取query token的embedding
    query_embedding = embeddings[query_token_id].to(device)
    query_token_text = tokenizer.convert_ids_to_tokens(query_token_id)
    print(f"\n查询token: id={query_token_id}, text='{query_token_text}'")
    
    # 5. 计算相似度
    print("正在计算相似度...")
    similarities = calculate_cosine_similarity(query_embedding, embeddings)
    
    # 6. 排序并获取top-k结果（排除自身）
    # 将自身相似度设为-1以排除
    similarities[query_token_id] = -1
    
    top_similarities, top_indices = torch.topk(similarities, k=min(top_k, vocab_size))
    
    # 7. 打印结果
    print(f"\n{'-'*80}")
    print(f"与 token '{query_token_text}' (id={query_token_id}) 最相似的{top_k}个token:")
    print(f"{'-'*80}")
    print(f"{'Rank':<6} {'Token ID':<10} {'Token Text':<20} {'Similarity':<12}")
    print(f"{'-'*80}")
    
    for rank, (sim, token_id) in enumerate(zip(top_similarities, top_indices), 1):
        token_text = tokenizer.convert_ids_to_tokens(token_id.item())
        # 处理特殊token的显示
        if token_text.startswith('<'):
            displayed_text = token_text
        else:
            displayed_text = repr(token_text)
        
        print(f"{rank:<6} {token_id.item():<10} {displayed_text:<20} {sim.item():<12.6f}")


def main():
    parser = argparse.ArgumentParser(description="计算token相似度")
    parser.add_argument("--model_path", type=str, required=True, help="本地模型文件夹路径")
    parser.add_argument("--token_id", type=int, required=True, help="查询的token ID")
    parser.add_argument("--top_k", type=int, default=50, help="返回最相似的token数量 (默认: 50)")
    
    args = parser.parse_args()
    
    # 运行
    try:
        find_similar_tokens(
            model_path=args.model_path,
            query_token_id=args.token_id,
            top_k=args.top_k
        )
    except Exception as e:
        print(f"错误: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    main()