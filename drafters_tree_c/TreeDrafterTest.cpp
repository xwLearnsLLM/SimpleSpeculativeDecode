#include "TreeDrafter.h"

#include <cstdio>


int main() {
    int N_REQUEST = 3;
    int N_TOK_P   = 32;
    int N_TOK_D   = 16;
    int sequences [N_REQUEST][2][N_TOK_P] = {
        { {1,2,3,4,5,3,4,6,8,3,4,6,6,8,3,4,4,5,2,1,3,7,6,5,4,4,3,2,2,3,4,4},
          {6,7,4,3,4,5,7,4,3,4,5,6,7,8,7,2} },
        { {2,2,3,4,5,3,5,6,8,3,4,6,6,8,2,3,4,5,2,1,3,7,6,5,4,9,3,2,2,3,4,4},
          {6,7,4,3,2,1,7,2,3,4,5,6,7,1,7,4} },
        { {2,2,3,4,5,2,1,3,7,6,5,4,4,3,2,3,4,5,2,1,3,7,6,5,4,9,3,2,2,3,8,2},
          {6,7,4,3,1,1,7,2,4,4,5,6,7,1,3,2} }
    };
    
    TreeDrafter drafter (6,5);
    
    for (int i_request=0; i_request<N_REQUEST; i_request++) {
        int *p_prefill = sequences[i_request][0];
        int *p_decode  = sequences[i_request][1];
        
        drafter.new_request(p_prefill, N_TOK_P);
        
        printf("=== Request %d ===\n", i_request);
        
        for (int step=0, pos=0; pos<N_TOK_D; step++) {
            int tok_a = p_decode[pos];
            int tok_d = drafter.predict();
            
            printf("req%d, step%d, pos%d, actual=%d, pred=%d\n", i_request, step, pos, tok_a, tok_d);
            
            if (tok_a == tok_d) {
                drafter.add_tok(tok_a);
                pos ++;
            }
            
            if (pos < N_TOK_D) {
                drafter.add_tok(p_decode[pos]);
                pos ++;
            }
        }
    }
}

