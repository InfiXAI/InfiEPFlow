OUTPUT_DIR_NAME=moonlight_ep8
PRETRAIN_SCRIPT="$MEGATRON_PATH/pretrain_gpt.py"
NUM_LAYERS=${NUM_LAYERS:-20}
NUM_EXPERTS=${NUM_EXPERTS:-64}

# Moonlight-16B with a dense first layer and MLA.
MODEL_ARGS=(
    --num-layers "$NUM_LAYERS"
    --hidden-size 2048
    --ffn-hidden-size 11264
    --num-attention-heads 16
    --multi-latent-attention
    --kv-lora-rank 512
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --max-position-embeddings "$SEQ_LENGTH"
    --position-embedding-type rope
    --use-rotary-position-embeddings
    --rotary-percent 1.0
    --rotary-base 50000
    --rope-type rope
    --rope-fp32
    --no-rope-fusion
    --disable-bias-linear
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --swiglu
    --untie-embeddings-and-output-weights
    --padded-vocab-size 163840
    --attention-backend fused
    --num-experts "$NUM_EXPERTS"
    --moe-layer-freq "([0]+[1]*$((NUM_LAYERS - 1)))"
    --moe-ffn-hidden-size 1408
    --moe-shared-expert-intermediate-size 2816
    --moe-router-topk 6
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 1e-2
    --moe-router-topk-scaling-factor 2.446
    --moe-router-pre-softmax
    --moe-router-num-groups 1
    --moe-router-group-topk 1
    --moe-router-load-balancing-type seq_aux_loss
    "${MOE_ARGS[@]}"
)
