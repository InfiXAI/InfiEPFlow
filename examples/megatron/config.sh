# Arguments and environment shared by the Megatron examples.
# Paths
INFIEPFLOW_PATH=${INFIEPFLOW_ROOT:?}
MEGATRON_PATH=${MEGATRON_ROOT:?}

# Use the tokenizer that prepared your indexed dataset.
TOKENIZER_PATH=${TOKENIZER_PATH:?Set TOKENIZER_PATH to the matching tokenizer directory}
DATA_CACHE_PATH=${DATA_CACHE_PATH:-$INFIEPFLOW_PATH/.cache/data}
read -r -a DATA_PATH <<< "${DATA_PATH:?Set DATA_PATH to weighted Megatron dataset prefixes}"

# ============================================================
# Parallelism and training configuration
# ============================================================
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
TP=1
PP=1
EP=${EP:-8}
CP=1
ETP=1
MBS=2
GBS=512
SEQ_LENGTH=8192

TRAIN_ITERS=${STEPS:-30}
AUX_LOSS_COEFF=1e-4

# ============================================================
# Environment
# ============================================================
export NVTE_FRAMEWORK=pytorch
export OMP_NUM_THREADS=2
export MAX_JOBS=4
export CUDA_DEVICE_MAX_CONNECTIONS=32
export NVTE_USE_CUTLASS_GROUPED_GEMM=0

# DeepEP v2 uses explicit event lifetimes to reduce allocator retention.
export EP_AVOID_RECORD_STREAM=1
# Use the native caching allocator with expandable segments.
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-backend:native,expandable_segments:True}}
unset PYTORCH_CUDA_ALLOC_CONF

export NCCL_GRAPH_REGISTER=0
export NCCL_COMM_SPLIT_SHARE_RESOURCES=0
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export TORCH_CUDA_ARCH_LIST=9.0

# Persistent caches; keep DeepEP's existing default JIT cache.
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$INFIEPFLOW_PATH/.cache/extensions}
# Reuse persistent Triton and TorchInductor caches.
export TRITON_CACHE_DIR=$INFIEPFLOW_PATH/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$INFIEPFLOW_PATH/.cache/inductor

export PYTHONPATH="$INFIEPFLOW_ENV_ROOT/python:$MEGATRON_PATH${PYTHONPATH:+:$PYTHONPATH}"
export EP_NCCL_ROOT_DIR="$INFIEPFLOW_ENV_ROOT/nccl"
export LD_LIBRARY_PATH="$EP_NCCL_ROOT_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$EP_NCCL_ROOT_DIR/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export EP_JIT_CACHE_DIR=${EP_JIT_CACHE_DIR:-$INFIEPFLOW_PATH/.cache/deepep}

# ============================================================
# Comparison groups
# ============================================================
DEEPEP_NUM_SMS=20
INFIEPFLOW_ARGS=()
case $MODE in
    baseline)
        ;;
    force)
        INFIEPFLOW_ARGS+=(--moe-router-force-load-balancing)
        ;;
    infiepflow)
        INFIEPFLOW_ARGS+=(--moe-infiepflow)
        INFIEPFLOW_ARGS+=(--moe-infiepflow-weight-overlap)
        ;;
    *)
        echo "Unknown experiment mode: $MODE" >&2
        exit 2
        ;;
esac
INFIEPFLOW_ARGS+=(
    --moe-infiepflow-max-load-cap 1.03
    --moe-infiepflow-inter-node-cost 3.0
)

MOE_ARGS=(
    --moe-aux-loss-coeff "$AUX_LOSS_COEFF"
    --moe-router-dtype fp32
    --moe-router-weight-fp32
    --moe-grouped-gemm
    --moe-router-fusion
    --moe-permute-fusion
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep_v2
    --moe-deepep-num-sms "$DEEPEP_NUM_SMS"
    --moe-deepep-v2-max-tokens-per-rank 0
    --moe-deepep-v2-route-order v1
)

# ============================================================
# Training: no checkpoint load/save, MoE-only recompute
# ============================================================
TRAINING_ARGS=(
    --tensor-model-parallel-size "$TP"
    --pipeline-model-parallel-size "$PP"
    --expert-model-parallel-size "$EP"
    --context-parallel-size "$CP"
    --expert-tensor-parallel-size "$ETP"
    --micro-batch-size "$MBS"
    --global-batch-size "$GBS"
    --seed 1236
    --train-iters "$TRAIN_ITERS"
    --seq-length "$SEQ_LENGTH"
    --distributed-timeout-minutes 120
    --lr 2.7e-4
    --min-lr 5e-5
    --lr-warmup-iters 5
    --lr-decay-style constant
    --weight-decay 0.1
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --init-method-std 0.02
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.95
    --adam-eps 1e-15
    --bf16
    --use-distributed-optimizer
    --accumulate-allreduce-grads-in-fp32
    --overlap-grad-reduce
    --overlap-param-gather
    --no-masked-softmax-fusion
    --attention-softmax-in-fp32

    --recompute-granularity selective
    --recompute-modules moe
    --cuda-graph-impl transformer_engine
    --cuda-graph-scope attn
    --cuda-graph-warmup-steps 3
    --manual-gc
    --no-load-optim
    --no-load-rng
    --override-opt-param-scheduler

    # Native inter-batch EP-overlap remains disabled.
    # --overlap-moe-expert-parallel-comm
)

# ============================================================
# Data
# ============================================================
DATA_ARGS=(
    --tokenizer-type HuggingFaceTokenizer
    --tokenizer-model "$TOKENIZER_PATH"
    --data-path "${DATA_PATH[@]}"
    --data-cache-path "$DATA_CACHE_PATH"
    --split 100,0,0
    --num-dataset-builder-threads 32
    --num-workers 8
    --no-create-attention-mask-in-dataloader
    --eod-mask-loss
    --no-mmap-bin-files
)

# ============================================================
# Logging
# ============================================================
LOGGING_ARGS=(
    --log-interval 1
    --log-throughput
    --log-params-norm
    --log-num-zeros-in-grad
    --log-energy
    --moe-per-layer-logging
    --eval-interval "$((TRAIN_ITERS + 1))"
    --eval-iters 0
)
