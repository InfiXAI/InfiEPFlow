OUTPUT_DIR_NAME=qwen3_ep8
PRETRAIN_SCRIPT="$INFIEPFLOW_PATH/examples/megatron/qwen3_30b_a3b/pretrain.py"
NUM_LAYERS=${NUM_LAYERS:-20}
NUM_EXPERTS=${NUM_EXPERTS:-128}

# ============================================================
# Model: Qwen3-30B-A3B, reduced to 20 layers
# ============================================================
MODEL_ARGS=(
    --num-layers "$NUM_LAYERS"
    --hidden-size 2048
    --ffn-hidden-size 6144
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 4
    --kv-channels 128
    --qk-layernorm
    --max-position-embeddings "$SEQ_LENGTH"
    --position-embedding-type rope
    --use-rotary-position-embeddings
    --rotary-percent 1.0
    --rotary-base 1000000
    --rope-fp32
    --no-rope-fusion
    --disable-bias-linear
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --swiglu
    --untie-embeddings-and-output-weights
    --padded-vocab-size 151936
    --attention-backend fused
    --num-experts "$NUM_EXPERTS"
    --moe-layer-freq 1
    --moe-ffn-hidden-size 768
    --moe-router-topk 8
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 1e-2
    --moe-router-topk-scaling-factor 1.0
    --moe-router-load-balancing-type global_aux_loss
    "${MOE_ARGS[@]}"
)
