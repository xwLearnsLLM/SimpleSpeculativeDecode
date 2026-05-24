import torch
import argparse
from safetensors import safe_open
from transformers import AutoTokenizer
from pathlib import Path
from typing import List, Set, Dict
from collections import defaultdict


class UnionFind:
    """并查集数据结构，高效管理组合并"""
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n
    
    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x: int, y: int) -> bool:
        root_x, root_y = self.find(x), self.find(y)
        if root_x == root_y:
            return False
        
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1
        return True
    
    def get_groups(self) -> Dict[int, Set[int]]:
        """返回所有组：key=根节点, value=组成员集合"""
        groups = defaultdict(set)
        for i in range(len(self.parent)):
            root = self.find(i)
            groups[root].add(i)
        return groups


def load_embedding_matrix(model_path: str, device: str = "cpu"):
    """从safetensors文件加载embedding矩阵"""
    model_path = Path(model_path)
    safetensor_files = list(model_path.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"未在 {model_path} 中找到 .safetensors 文件")
    
    for file in safetensor_files:
        with safe_open(file, framework="pt", device=device) as f:
            if "model.embed_tokens.weight" in f.keys():
                return f.get_tensor("model.embed_tokens.weight")
    
    raise KeyError("未找到embedding权重 'model.embed_tokens.weight'")


def build_adjacency_sets(
    embeddings: torch.Tensor, 
    threshold: float, 
    top_k: int = 1000,
    device: str = "cpu",
    batch_size: int = 1000
) -> List[Set[int]]:
    """
    为每个token构建邻接集合：相似度>threshold且在其top-k最相似token中的邻居
    """
    vocab_size, embed_dim = embeddings.shape
    print(f"词汇表大小: {vocab_size}, Embedding维度: {embed_dim}")
    print(f"使用top-k={top_k}优化，阈值={threshold}")
    
    embeddings_norm = embeddings / embeddings.norm(dim=-1, keepdim=True)
    embeddings_norm = embeddings_norm.to(device)
    
    adjacency = [set() for _ in range(vocab_size)]
    
    print("开始计算相似度并构建邻接表...")
    total_batches = (vocab_size + batch_size - 1) // batch_size
    
    for batch_start in range(0, vocab_size, batch_size):
        batch_end = min(batch_start + batch_size, vocab_size)
        
        if batch_start % (batch_size * 10) == 0:
            print(f"  处理batch {batch_start//batch_size + 1}/{total_batches}...")
        
        batch_embs = embeddings_norm[batch_start:batch_end]
        sim_matrix = torch.matmul(batch_embs, embeddings_norm.T)
        
        for i in range(batch_embs.shape[0]):
            token_id = batch_start + i
            sim_matrix[i, token_id] = -1
            
            topk_sim, topk_idx = torch.topk(sim_matrix[i], k=min(top_k, vocab_size-1))
            mask = topk_sim > threshold
            if mask.any():
                neighbors = topk_idx[mask].cpu().tolist()
                adjacency[token_id].update(neighbors)
    
    return adjacency


def cluster_tokens(
    model_path: str,
    threshold: float = 0.75,
    top_k: int = 500,
    device: str = "cpu",
    max_tokens: int = None
) -> Dict[int, Set[int]]:
    """
    主聚类函数
    """
    print("正在加载分词器和embedding矩阵...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    embeddings = load_embedding_matrix(model_path, device)
    
    vocab_size = embeddings.shape[0]
    if max_tokens:
        vocab_size = min(vocab_size, max_tokens)
        embeddings = embeddings[:vocab_size]
        print(f"限制处理前 {vocab_size} 个token")
    
    adjacency = build_adjacency_sets(
        embeddings, threshold, top_k, device, batch_size=500
    )
    
    uf = UnionFind(vocab_size)

    last_merged_count = -1
    
    print("开始迭代合并组...")
    iteration = 0
    while True:
        iteration += 1
        merged_count = 0
        
        groups = uf.get_groups()
        group_roots = list(groups.keys())
        
        print(f"  第{iteration}轮迭代，当前组数: {len(groups)}")
        
        merged_this_round = set()
        for i, root1 in enumerate(group_roots):
            if root1 in merged_this_round:
                continue
            
            group1 = groups[root1]
            
            for root2 in group_roots[i+1:]:
                if root2 in merged_this_round:
                    continue
                
                group2 = groups[root2]
                
                # 检查是否可以合并
                rep_token = next(iter(group1))
                if group2.issubset(adjacency[rep_token]):
                    uf.union(root1, root2)
                    merged_count += 1
                    merged_this_round.add(root1)
                    merged_this_round.add(root2)
                    break
        
        if merged_count == 0 or (merged_count == 1 and last_merged_count == 1):
            print(f"  没有组可以合并，算法收敛")
            break
        
        print(f"  本轮合并了 {merged_count} 对组")

        last_merged_count = merged_count
    
    return uf.get_groups()


def save_group_assignments(
    groups: Dict[int, Set[int]],
    tokenizer,
    output_file: str,
    max_tokens: int = None
):
    """
    保存每个token的组号到文件
    格式:
    [
    0,   # 0 "token_text"
    1,   # 1 "token_text"
    0,   # 2 "token_text"
    ...
    ]
    """
    vocab_size = len(tokenizer)
    if max_tokens:
        vocab_size = min(vocab_size, max_tokens)
    
    # 创建token_id到组号的映射
    token_to_group = [-1] * vocab_size
    
    # 分配组号（从0开始）
    for group_id, (root, group) in enumerate(groups.items()):
        for token_id in group:
            if token_id < vocab_size:
                token_to_group[token_id] = group_id
    
    # 检查是否有未分配的token
    unassigned = [i for i, g in enumerate(token_to_group) if g == -1]
    if unassigned:
        print(f"⚠️  警告: 有 {len(unassigned)} 个token未被分配到任何组")
        for i in unassigned:
            token_to_group[i] = -1  # 标记为-1
    
    # 写入文件
    print(f"\n正在保存组号映射到 {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("[\n")
        
        for token_id in range(vocab_size):
            group_id = token_to_group[token_id]
            token_text = tokenizer.convert_ids_to_tokens(token_id)
            
            # 处理特殊字符，确保在注释中能正确显示
            token_text_repr = repr(token_text)
            
            # 格式化输出，对齐列
            line = f"{group_id:>6},   # {token_id:<8} {token_text_repr}\n"
            f.write(line)
        
        f.write("]\n")
    
    print(f"✅ 保存完成！共 {vocab_size} 个token的分组信息已写入文件")


def print_clusters(groups, tokenizer, top_k_groups=20, max_tokens_per_group=20):
    """打印聚类结果"""
    sorted_groups = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)
    
    print(f"\n{'='*100}")
    print(f"聚类完成！总组数: {len(groups)}")
    print(f"{'='*100}\n")
    
    print("按组大小排序（仅显示前{}个组）：".format(top_k_groups))
    print(f"{'='*100}")
    
    for rank, (root, group) in enumerate(sorted_groups[:top_k_groups], 1):
        print(f"\n【第{rank}大组】 根Token ID: {root}, 组大小: {len(group)}")
        print(f"{'-'*100}")
        
        tokens_info = []
        for token_id in sorted(group)[:max_tokens_per_group]:
            token_text = tokenizer.convert_ids_to_tokens(token_id)
            if not token_text.startswith('<'):
                token_text = repr(token_text)
            tokens_info.append(f"{token_id}:{token_text}")
        
        print("Tokens: " + ", ".join(tokens_info))
        
        if len(group) > max_tokens_per_group:
            print(f"  ... 还有 {len(group) - max_tokens_per_group} 个token未显示")
    
    sizes = [len(g) for g in groups.values()]
    print(f"\n{'='*100}")
    print("统计信息:")
    print(f"  总组数: {len(groups)}")
    print(f"  最大组大小: {max(sizes)}")
    print(f"  最小组大小: {min(sizes)}")
    print(f"  平均组大小: {sum(sizes)/len(sizes):.2f}")
    print(f"  单元素组数量: {sizes.count(1)}")
    print(f"{'='*100}")


def main():
    parser = argparse.ArgumentParser(description="基于相似度的Token聚类")
    parser.add_argument("--model_path", type=str, required=True,
                        help="本地模型文件夹路径")
    parser.add_argument("--threshold", type=float, default=0.75,
                        help="相似度阈值 (默认: 0.75)")
    parser.add_argument("--top_k", type=int, default=500,
                        help="每个token考虑的top-k最相似token (默认: 500)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="计算设备: 'cpu' 或 'cuda' (默认: cpu)")
    parser.add_argument("--max_tokens", type=int, default=None,
                        help="限制处理的token数量（用于测试）")
    parser.add_argument("--output_file", type=str, default="token_groups.txt",
                        help="输出文件路径 (默认: token_groups.txt)")
    
    args = parser.parse_args()
    
    try:
        # 运行聚类
        groups = cluster_tokens(
            model_path=args.model_path,
            threshold=args.threshold,
            top_k=args.top_k,
            device=args.device,
            max_tokens=args.max_tokens
        )
        
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        
        # 打印聚类结果
        print_clusters(groups, tokenizer)
        
        # 保存组号映射
        save_group_assignments(
            groups=groups,
            tokenizer=tokenizer,
            output_file=args.output_file,
            max_tokens=args.max_tokens
        )
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    main()