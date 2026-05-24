MODEL_PATH=/mnt/e/LLM/models/Qwen2.5-0.5B/
DATASET_PATH=../dataset/govreport.txt
N=1
C=2

echo "dataset=$DATASET_PATH, N_MAX_TOKS=$N, N_MAX_REQUEST_COUNT=$C"
# python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 1 -t PLD    -c $C -n $N
# python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 0 -t MOMHN  -c $C -n $N
# python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 1 -t MOMHN  -c $C -n $N
# python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 0 -t MOP    -c $C -n $N
# python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 0 -t MOP    -c $C -n $N

python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 1 -t Suffix -c $C -n $N
#python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 1 -t Tree   -c $C -n $N
python simulate_drafter.py -m $MODEL_PATH -d $DATASET_PATH -g 1 -t MOP    -c $C -n $N
