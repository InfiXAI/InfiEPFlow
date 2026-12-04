#!/usr/bin/env bash
set -euo pipefail
recipe_dir=$1
shift
MODE=${1:?Choose baseline|force|infiepflow}
shift
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export INFIEPFLOW_ROOT=${INFIEPFLOW_ROOT:-$(cd -- "$script_dir/../.." && pwd)}
export MEGATRON_ROOT=${MEGATRON_ROOT:-$INFIEPFLOW_ROOT/3rdparty/Megatron-LM}
export INFIEPFLOW_ENV_ROOT=${INFIEPFLOW_ENV_ROOT:-$INFIEPFLOW_ROOT/build/env}
source "$script_dir/config.sh"
source "$recipe_dir/config.sh"
export OUTPUT=${OUTPUT:-$INFIEPFLOW_ROOT/artifacts/$OUTPUT_DIR_NAME/$MODE-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUTPUT"
cd "$MEGATRON_PATH"
exec torchrun \
    --nproc_per_node "$GPUS_PER_NODE" \
    --nnodes "$NNODES" \
    --node_rank "$NODE_RANK" \
    --master_addr "${MASTER_ADDR:-localhost}" \
    --master_port "${MASTER_PORT:-29400}" \
    "$PRETRAIN_SCRIPT" "${MODEL_ARGS[@]}" "${TRAINING_ARGS[@]}" \
    "${DATA_ARGS[@]}" "${INFIEPFLOW_ARGS[@]}" "${LOGGING_ARGS[@]}" "$@"
