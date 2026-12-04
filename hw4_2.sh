#!/bin/bash
DATA_ROOT_DIR=$1
OUTPUT_DIR=$2
model_pth="output_1000"  # relative path from root
N_VIEWS=(3)
gs_train_iter=1000 

# Function to get the id of an available GPU
get_available_gpu() {
    local mem_threshold=500
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -v threshold="$mem_threshold" -F', ' '
    $2 < threshold { print $1; exit }
    '
}

run_on_gpu() {
    GPU_ID=$1
    N_VIEW=$2
    ITER=$3
    SOURCE_PATH=$DATA_ROOT_DIR       # now using HW4 format
    MODEL_PATH=$model_pth
    output_PATH=$OUTPUT_DIR
    mkdir -p ${output_PATH}
    echo "Rendering test views..."
    CUDA_VISIBLE_DEVICES=${GPU_ID} python InstantSplat/render.py \
        -s ${SOURCE_PATH} \
        -m ${MODEL_PATH} \
        --output_path ${output_PATH} \
        -r 1 \
        --n_views ${N_VIEW} \
        --iterations ${ITER} \
        --eval 
    echo "Done"

}

# Example usage: get available GPU and run rendering
for N_VIEW in "${N_VIEWS[@]}"; do
    GPU_ID=$(get_available_gpu)
    if [ -z "$GPU_ID" ]; then
        echo "No available GPU found. Waiting..."
        sleep 60
        GPU_ID=$(get_available_gpu)
    fi
    
    if [ -n "$GPU_ID" ]; then
        echo "Running on GPU $GPU_ID with $N_VIEW views"
        run_on_gpu $GPU_ID $N_VIEW $gs_train_iter
    else
        echo "Still no GPU available. Skipping..."
    fi
done

