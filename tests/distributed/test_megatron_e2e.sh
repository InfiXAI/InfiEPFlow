#!/usr/bin/env bash
set -euo pipefail

# Run two EP8 training steps on synthetic data. Optional arguments are passed to Megatron.
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
prefix=${INFIEPFLOW_ENV_ROOT:-$repo/build/env}
megatron=${MEGATRON_ROOT:-$repo/3rdparty/Megatron-LM}
export EP_NCCL_ROOT_DIR=${EP_NCCL_ROOT_DIR:-$prefix/nccl}
export PYTHONPATH="$prefix/python:$megatron${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$EP_NCCL_ROOT_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_GRAPH_REGISTER=0 NCCL_COMM_SPLIT_SHARE_RESOURCES=0
export NVTE_USE_CUTLASS_GROUPED_GEMM=0 EP_AVOID_RECORD_STREAM=1

torchrun --standalone --nproc-per-node=8 "$megatron/pretrain_gpt.py" \
    --mock-data --tokenizer-type NullTokenizer --vocab-size 1024 --num-workers 0 \
    --no-create-attention-mask-in-dataloader \
    --num-layers 2 --hidden-size 256 --ffn-hidden-size 512 --num-attention-heads 4 \
    --seq-length 256 --max-position-embeddings 256 --micro-batch-size 1 --global-batch-size 16 \
    --transformer-impl transformer_engine --bf16 --swiglu --disable-bias-linear \
    --attention-dropout 0 --hidden-dropout 0 \
    --num-experts 32 --moe-ffn-hidden-size 128 --moe-router-topk 4 \
    --moe-router-load-balancing-type none --expert-model-parallel-size 8 --moe-grouped-gemm \
    --moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep_v2 \
    --moe-infiepflow --moe-infiepflow-weight-overlap --moe-infiepflow-max-load-cap 1.0 \
    --use-distributed-optimizer --accumulate-allreduce-grads-in-fp32 \
    --overlap-grad-reduce --overlap-param-gather \
    --lr 1e-4 --lr-decay-style constant --train-iters 2 --eval-interval 3 --eval-iters 0 --log-interval 1 \
    "$@" | awk '
    { print; fflush() }
    /iteration +[12] *\/ *2 *\|/ {
        if ($0 !~ /lm loss: +[0-9.]+[Ee][+-][0-9]+ *\|/ ||
            $0 !~ /number of skipped iterations: +0 *\|/ ||
            $0 !~ /number of nan iterations: +0/) failed = 1
        ++steps
    }
    END { if (failed || steps != 2) exit 1 }
'
echo "Megatron EP8 completed two optimizer steps"
