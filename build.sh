#!/usr/bin/env bash
set -euo pipefail

# Run scripts/patch.sh once after initializing the submodules.
repo=$(cd -- "$(dirname -- "$0")" && pwd)
case ${1:-all} in
    deps) steps=(build_deps) ;;
    infiepflow) steps=(build_infiepflow) ;;
    all) steps=(build_deps build_infiepflow) ;;
    *) printf 'Usage: %s [all|deps|infiepflow]\n' "${0##*/}" >&2; exit 2 ;;
esac

# Share one installation prefix between dependency and infiepflow builds.
prefix=${INFIEPFLOW_ENV_ROOT:-$repo/build/env}
mkdir -p "$prefix"
prefix=$(cd -- "$prefix" && pwd)
export INFIEPFLOW_ENV_ROOT=$prefix
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=${MAX_JOBS:-4} OMP_NUM_THREADS=2
export NVTE_FRAMEWORK=pytorch PIP_CONSTRAINT=""
export PIP_CACHE_DIR="$prefix/pip-cache" TMPDIR="$prefix/tmp"
mkdir -p "$TMPDIR"

# Select the same NCCL installation for linking and runtime loading.
export EP_NCCL_ROOT_DIR="$prefix/nccl"
export LD_LIBRARY_PATH="$EP_NCCL_ROOT_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$EP_NCCL_ROOT_DIR/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONPATH="$prefix/python${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$prefix/python" "$prefix/wheels"
# Install only wheels produced by this invocation.
wheel_dir=$(mktemp -d "$TMPDIR/infiepflow-wheels.XXXXXX")
trap 'rm -rf -- "$wheel_dir"' EXIT

build_wheel() {
    local source_dir=$1
    local distribution=$2
    (
        cd "$source_dir"
        python3 setup.py bdist_wheel --dist-dir "$wheel_dir"
    )
    local wheels=("$wheel_dir"/"$distribution"-*.whl)
    python3 -m pip install --no-deps --upgrade --target "$prefix/python" "${wheels[@]}"
    cp -- "${wheels[@]}" "$prefix/wheels/"
}

build_deps() {
    make -C "$repo/3rdparty/NCCL" -j "$MAX_JOBS" src.build \
        BUILDDIR="$EP_NCCL_ROOT_DIR" NVCC_GENCODE='-gencode=arch=compute_90,code=sm_90'
    # DeepEP links against the NCCL installation built above.
    build_wheel "$repo/3rdparty/DeepEP" deep_ep
}

build_infiepflow() {
    if [[ ! -f "$EP_NCCL_ROOT_DIR/include/nccl.h" ||
          ! -f "$EP_NCCL_ROOT_DIR/lib/libnccl.so" ||
          ! -d "$prefix/python/deep_ep" ]]; then
        printf 'Build NCCL and DeepEP first with bash build.sh deps\n' >&2
        return 1
    fi
    build_wheel "$repo" infiepflow_moe
}

for step in "${steps[@]}"; do
    "$step"
done
printf 'Installed build artifacts in %s\n' "$prefix"
