from TreeDrafterPy import TreeDrafter


if __name__ == "__main__":
    sequences = [
        [
            [1,2,3,4,5,3,4,6,8,3,4,6,6,8,3,4,4,5,2,1,3,7,6,5,4,4,3,2,2,3,4,4],
            [6,7,4,3,4,5,7,4,3,4,5,6,7,8,7,2]
        ],
        [
            [2,2,3,4,5,3,5,6,8,3,4,6,6,8,2,3,4,5,2,1,3,7,6,5,4,9,3,2,2,3,4,4],
            [6,7,4,3,2,1,7,2,3,4,5,6,7,1,7,4]
        ],
        [
            [2,2,3,4,5,2,1,3,7,6,5,4,4,3,2,3,4,5,2,1,3,7,6,5,4,9,3,2,2,3,8,2],
            [6,7,4,3,1,1,7,2,4,4,5,6,7,1,3,2]
        ]
    ]

    drafter = TreeDrafter(max_depth_g=6, max_depth_l=5)
    
    for (i_request, (toks_prefill, toks_decode)) in enumerate(sequences) :
        print(f"=== Request {i_request} ===")
        
        drafter.new_request(toks_prefill)
        
        step = 0
        pos = 0
        
        while pos < len(toks_decode) :
            tok_a = toks_decode[pos]  # Read from prefill sequence
            tok_d = drafter.predict()
            
            print(f"  step{step}, pos{pos}: actual={tok_a}, pred={tok_d}")
            
            if tok_a == tok_d:
                drafter.add_tok(tok_a)
                pos += 1
            
            if pos < len(toks_decode):
                drafter.add_tok(toks_decode[pos])
                pos += 1
            
            step += 1
        
        print()
    
    print("Test completed!")
