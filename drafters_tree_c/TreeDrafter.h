#ifndef __TREE_PREDICTOR__
#define __TREE_PREDICTOR__


#include <cstddef>
#include <cstdint>
#include <cstring>


#define N_TOK_GROUP         2560
#define N_TOK_IN_GROUP      64
#define TOK_RANGE           (N_TOK_GROUP * N_TOK_IN_GROUP)
#define HIST_THRESH         255



class NearWindow {
private:
    int win [16];
    
public:
    void clear () {
        for (int i=0; i<16; i++) {
            win[i] = -1;
        }
    }
    
    NearWindow () {
        this->clear();
    }
    
    void add (int tok) {
        for (int i=0; i<15; i++) {
            win[i] = win[i+1];
        }
        win[15] = tok;
    }
    
    void new_sequence (const int *p_tok_seq, int n_tok) {
        this->clear();
        for (int i=15; i>=0 && n_tok>0; i--) {
            n_tok--;
            win[i] = p_tok_seq[n_tok];
        }
    }
    
    const int* get_suffix_seq (int &len) const {
        int i;
        for (i=16; i>0; i--) {
            if (win[i-1] < 0) {
                break;
            }
        }
        if (len > 16 - i) {
            len = 16 - i;
        }
        return &win[16-len];
    }
};



class TokenNode {
private:
    TokenNode ** sub_node_pool [N_TOK_GROUP]; // 二级树形结构: 512个组，每组384个token
    int      newest_next_tok;                 // 当前节点的最新next-token。无效值=-1，有效值≥0
    int      depth;                           // 节点在树中的深度
    int      depth_thresh;
    uint8_t *hist;
    
    // 获取子节点，若不存在则返回NULL
    TokenNode* get_sub (int tok) const {
        int i_tok_group    = tok / N_TOK_IN_GROUP; // 该token所属的group
        int i_tok_in_group = tok % N_TOK_IN_GROUP; // 该token在group中的编号
        TokenNode ** p_group = sub_node_pool[i_tok_group];
        if (p_group) {
            return p_group[i_tok_in_group];
        } else {
            return NULL;
        }
    }
    
    // 获取子节点，若不存在则创建，若创建失败就返回NULL
    TokenNode* get_or_create_sub (int tok) {
        int i_tok_group    = tok / N_TOK_IN_GROUP; // 该token所属的group
        int i_tok_in_group = tok % N_TOK_IN_GROUP; // 该token在group中的编号
        TokenNode *** pp_group = &(sub_node_pool[i_tok_group]);
        if (*pp_group == NULL) {                   // 如果该组还没有分配，先分配
            *pp_group = new TokenNode*[N_TOK_IN_GROUP](); // 会把指针数组中的所有指针初始化为NULL
            if (*pp_group == NULL) {
                return NULL;
            }
        }
        TokenNode **pp_sub_node = &((*pp_group)[i_tok_in_group]);
        if (*pp_sub_node == NULL) {
            *pp_sub_node = new TokenNode(depth+1, depth_thresh);
        }
        return *pp_sub_node;
    }
    
    // 更新 newest_next_tok
    void update_newest_next_tok (int next_tok) {
        if (next_tok >= 0) {
            if (depth <= depth_thresh && newest_next_tok >= 0) {
                if (hist == NULL) {
                    hist = new uint8_t [TOK_RANGE]();
                    if (hist) {
                        hist[newest_next_tok] = 1;
                    }
                }
                if (hist) {
                    hist[next_tok] ++;
                    if (hist[next_tok] >= HIST_THRESH) {  // hist中的值超过一个阈值
                        for (int i=0; i<TOK_RANGE; i++) { // hist中的所有值除以2
                            hist[i] >>= 1;                // hist中的所有值除以2
                        }
                    }
                }
            }
            newest_next_tok = next_tok;
        }
    }

public:
    int get_next_tok () const {
        if (hist) {
            int i_max = -1;
            uint8_t hist_max = 0;
            for (int i=0; i<TOK_RANGE; i++) {
                if (hist_max <= hist[i]) {
                    hist_max =  hist[i];
                    i_max = i;
                }
            }
            return i_max;
        } else {
            return newest_next_tok;
        }
    }
    
    // 构造方法
    TokenNode (int d, int dt) : 
        newest_next_tok(-1), depth(d), depth_thresh(dt), hist(NULL) 
    {
        memset(sub_node_pool, 0, sizeof(sub_node_pool));
    }
    
    // 析构方法
    ~TokenNode () {
        for (int i=0; i<N_TOK_GROUP; i++) {
            if (sub_node_pool[i]) {
                for (int j=0; j<N_TOK_IN_GROUP; j++) {
                    TokenNode *p_sub_node = sub_node_pool[i][j];
                    if (p_sub_node) {
                        delete p_sub_node; // 递归删除所有子节点
                    }
                }
                delete [] sub_node_pool[i];
            }
        }
        if (hist) {
            delete [] hist;
        }
    }
    
    // 添加token序列到当前节点
    void add_tok_sequence (const int *p_tok_seq, int n_tok) {
        if (n_tok > 0) {
            this->update_newest_next_tok(p_tok_seq[0]);
            TokenNode *p_sub = this->get_or_create_sub(p_tok_seq[0]);
            if (p_sub) {
                p_sub->add_tok_sequence(p_tok_seq+1, n_tok-1);  // 递归
            }
        }
    }
    
    // 查找token序列，返回最后一个节点。如果没找到，就返回NULL
    const TokenNode* find_tok_sequence (const int *p_tok_seq, int n_tok) const {
        if (n_tok > 0) {
            const TokenNode *p_sub = this->get_sub(p_tok_seq[0]);
            if (p_sub) {
                return p_sub->find_tok_sequence(p_tok_seq+1, n_tok-1);  // 递归
            } else {
                return NULL;
            }
        } else {
            return this;
        }
    }
};



class TokenTree {
private:
    TokenNode* trees [TOK_RANGE];
    int depth_thresh;
    
public:
    // 构造方法
    TokenTree (int dt) {
        depth_thresh = dt;
        memset(trees, 0, sizeof(trees));
    }
    
    void clear () {
        for (int i=0; i<TOK_RANGE; i++) {
            if (trees[i]) {
                delete trees[i];
                trees[i] = NULL;
            }
        }
    }
    
    // 析构方法
    ~TokenTree () {
        this->clear();
    }
    
    // decode时用: 添加单个序列
    void add_tok_seq (const int *p_tok_seq, int n_tok) {
        if (n_tok &&  p_tok_seq[0] >= 0) {
            if (trees[p_tok_seq[0]] == NULL) {
                trees[p_tok_seq[0]] = new TokenNode(1, depth_thresh);  // 创建新节点，该节点的深度是1
            }
            if (trees[p_tok_seq[0]]) {
                trees[p_tok_seq[0]]->add_tok_sequence(p_tok_seq+1, n_tok-1);
            }
        }
    }
    
    // prefill时用: 添加所有子序列
    void add_tok_sequence (const int *p_tok_seq, int n_tok, int max_depth) {
        if (max_depth > 0) {
            for (int i_start=0; i_start<n_tok; i_start++) { // 遍历所有长度不超过 max_depth 的子序列
                int n_tok_sub = n_tok - i_start;
                if (n_tok_sub > max_depth) {
                    n_tok_sub = max_depth;
                }
                this->add_tok_seq(p_tok_seq+i_start, n_tok_sub);
            }
        }
    }
    
    // 预测下一个token
    int predict (const int *p_tok_seq_prev, int n_tok, int &n_match) const {
        n_match = 0;
        for (int i_start=0; i_start<n_tok; i_start++) {  // 从最长后缀到最短后缀依次尝试
            const int *p_suffix = p_tok_seq_prev + i_start;
            int n_suffix = n_tok - i_start;
            if (p_suffix[0] >= 0) {
                if (trees[p_suffix[0]]) {
                    const TokenNode *dst_node = trees[p_suffix[0]]->find_tok_sequence(p_suffix+1, n_suffix-1);
                    if (dst_node) {
                        int pred_tok = dst_node->get_next_tok();
                        if (pred_tok >= 0) {
                            n_match = n_suffix;
                            return pred_tok;
                        }
                    }
                }
            }
        }
        return -1;  // 预测失败
    }
};



class TreeDrafter {
private:
    int max_depth_g;
    int max_depth_l;
    TokenTree *tree_g;
    TokenTree *tree_l;
    NearWindow window;
    
public:
    TreeDrafter (int mdg, int mdl) :
        max_depth_g(mdg), max_depth_l(mdl)
    {
        tree_g = new TokenTree(3);
        tree_l = new TokenTree(3);
    }
    
    ~TreeDrafter () {
        delete tree_g;
        delete tree_l;
    }
    
    // 启动一个新请求，并喂入prefill序列
    void new_request (const int *p_tok_seq, int n_tok) {
        tree_l->clear();
        tree_l->add_tok_sequence(p_tok_seq, n_tok, max_depth_l);
        tree_g->add_tok_sequence(p_tok_seq, n_tok, max_depth_g);
        window.new_sequence(p_tok_seq, n_tok);
    }
    
    // decode节点，加入一个新token
    void add_tok (int tok) {
        window.add(tok);
        int len_l = max_depth_l;
        int len_g = max_depth_g;
        const int *p_seq_l = window.get_suffix_seq(len_l);
        const int *p_seq_g = window.get_suffix_seq(len_g);
        tree_l->add_tok_seq(p_seq_l, len_l);
        tree_g->add_tok_seq(p_seq_g, len_g);
    }
    
    // 预测下一个token
    int predict () const {
        int len = (max_depth_g > max_depth_l) ? max_depth_g : max_depth_l;
        const int *p_seq = window.get_suffix_seq(len);
        int n_match_l, n_match_g;
        int tok_draft_l = tree_l->predict(p_seq, len, n_match_l);
        int tok_draft_g = tree_g->predict(p_seq, len, n_match_g);
        if (tok_draft_l >= 0 && (
               (n_match_l >= 6) ||
               (n_match_l >= 3 && n_match_l+1 >= n_match_g) ||
               (n_match_l >= n_match_g) ) ) {
            return tok_draft_l;
        } else {
            return tok_draft_g;
        }
    }
};


#endif // __TREE_PREDICTOR__
