#!/usr/bin/env bash
set -euo pipefail

if (( $# != 0 )); then
    printf 'Usage: bash scripts/patch.sh\n' >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "$0")/.." && pwd)

# Patch Megatron-LM for Qwen precision, the DeepEP v2 dispatcher, and infiepflow training integration.
git -C "$repo/3rdparty/Megatron-LM" apply --whitespace=nowarn \
    "$repo/patches/megatron/0001-qwen-precision.patch" \
    "$repo/patches/megatron/0002-deepep-v2-adapter.patch" \
    "$repo/patches/megatron/0003-infiepflow-integration.patch"

# Patch DeepEP to skip GIN for intra-node MoE, use precomputed dispatch counts, and stagger intra-node combine.
git -C "$repo/3rdparty/DeepEP" apply --whitespace=nowarn \
    "$repo/patches/deepep/0001-skip-intranode-moe-gin.patch" \
    "$repo/patches/deepep/0002-precomputed-dispatch-counts.patch" \
    "$repo/patches/deepep/0003-intranode-combine-stagger.patch"
