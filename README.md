# InfiEPFlow

InfiEPFlow is an online expert-parallel (EP) load balancing approach for mixture-of-experts (MoE) training. As the router's load-balancing mechanism evens out expert loads over training, the throughput gains from conventional EP load balancing diminish. InfiEPFlow improves end-to-end training efficiency throughout the run by reducing communication overhead while keeping expert computation balanced across ranks. We provide a runnable single-node training example built on open-source Megatron-LM and DeepEP v2.

[Quick Start](#quick-start) · [Installation](#installation) · [Performance](#performance) · [How it works](#how-it-works) · [Documentation](#documentation) · [License](LICENSE)

## Highlights

- **Communication-aware online planning.** InfiEPFlow jointly plans replica placement and token assignment for each layer and microbatch. It uses DeepEP's destination-rank deduplication to reduce EP traffic within a per-rank compute cap.
- **Fine-grained replica execution.** InfiEPFlow overlaps replica weight copies with master expert GEMMs and starts each replica as soon as its own weights are ready. It reuses replica weight and gradient buffers across layers.
- **End-to-end training.** In EP8 runs of Qwen3-30B-A3B and Moonlight-16B, InfiEPFlow delivers **1.64–1.73×** the throughput of the Megatron + DeepEP v2 baseline and **1.12–1.27×** Force Balance throughput under higher expert imbalance. Under lower imbalance, it delivers **1.10–1.15×** and **1.06–1.09×**, respectively. Force Balance adds forced load balancing to the same baseline. In the Qwen3 forward/backward breakdown, InfiEPFlow reduces EP communication time by **30–50%** relative to Force Balance.

## Performance

We reduce the layer counts of Qwen3-30B-A3B and Moonlight-16B to run both benchmarks on one 8-GPU Hopper node with EP8.

### Throughput under expert imbalance

InfiEPFlow delivers **1.64–1.73×** the throughput of the Megatron + DeepEP v2 baseline under higher imbalance and **1.10–1.15×** under lower imbalance.

![EP8 throughput and speedup for Qwen3-30B-A3B and Moonlight-16B under higher and lower imbalance](figures/ep8_tflops.png)

**Expert MaxVio** = max(*T*) / mean(*T*) − 1, where *T* contains the token counts for all experts.

### Throughput over training

MoE training commonly uses algorithmic load balancing strategies such as expert bias and auxiliary losses to make expert token loads more even as training progresses. As compute imbalance falls, UltraEP's throughput gain over Megatron narrows, and Megatron throughput approaches the Force Balance reference. InfiEPFlow keeps compute balanced across ranks and reduces EP communication, sustaining higher end-to-end throughput than Force Balance on both models.

![Per-GPU throughput and Megatron Expert MaxVio over training for Qwen3-30B-A3B and Moonlight-16B](figures/ep8_tflops_by_step.png)

Expert MaxVio uses global-batch token counts from layer 11 of each Megatron run.

1. **Expert bias update rate.** We use `1e-2` to reduce imbalance within a short run. Megatron defaults to `1e-3`. In our InfiX pretraining runs, Expert MaxVio can settle around **0.2–0.5** in most layers. [Megatron router settings](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md#router-arguments)
2. **Throughput over time.** Under severe early imbalance, the planner can co-locate experts selected by the same tokens and reduce communication. The last 100 steps show the throughput gain after expert loads become more even.

### Qwen3 load balance and step breakdown

In the 500-step Qwen3 comparison, expert MaxVio and MinVio decrease at layer 11 as training progresses, and Megatron's rank loads become more even. Online load balancing keeps rank loads close to Force Balance for both UltraEP and InfiEPFlow. The forward/backward breakdown shows that InfiEPFlow's lower EP communication time contributes to a shorter total of **26.6 s**, compared with **28.8 s** for Force Balance. InfiEPFlow reaches **251.3 TFLOP/s per GPU** in steady state, **1.09×** the Force Balance throughput.

![Expert and rank imbalance, throughput, and forward and backward time for Qwen3-30B-A3B](figures/qwen500_layer11.png)

## Installation

### Requirements

- **GPU and interconnect.** NVIDIA Hopper GPUs (SM90). All ranks in the EP group need NVLink peer access within a single NVLink domain.
- **CUDA Toolkit.** CUDA 12.3 or later on SM90.
- **Python environment.** Python 3.10 or later, CUDA-enabled PyTorch 2.10 or later, NumPy, and Transformer Engine.
- **Build tools.** A C++17 compiler, `pip`, `setuptools>=68`, and `wheel`.
- **NVSHMEM.** Headers and libraries for the legacy kernels included in the pinned DeepEP build.

The validated environment uses CUDA 13.1, Python 3.12, PyTorch `2.11.0a0`, and Transformer Engine 2.14.1. The build script sets `TORCH_CUDA_ARCH_LIST=9.0` for SM90.

### Build from source

From the repository root after cloning, initialize the pinned submodules, apply the patches, and build. [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) · [DeepEP](https://github.com/deepseek-ai/DeepEP) · [NCCL](https://github.com/NVIDIA/nccl)

```bash
git submodule update --init --recursive
bash scripts/patch.sh
bash build.sh
```

`scripts/patch.sh` applies the Megatron-LM and DeepEP patches once per fresh checkout. `build.sh` builds NCCL 2.30.4, then builds and installs DeepEP and InfiEPFlow. It writes NCCL to `build/env/nccl`, installed Python packages to `build/env/python`, and wheels to `build/env/wheels`. Set `INFIEPFLOW_ENV_ROOT` to use another installation prefix. [Patch script](scripts/patch.sh) · [Build script](build.sh)

Use `bash build.sh deps` to build the dependencies or `bash build.sh infiepflow` to rebuild InfiEPFlow against the dependencies in the same prefix.

## Quick Start

Use a Megatron indexed dataset and the tokenizer that prepared it. Set `TOKENIZER_PATH` to the tokenizer directory and `DATA_PATH` to a weight followed by the shared prefix of the dataset's `.bin` and `.idx` files. Run the Qwen3 recipe from the repository root on one eight-GPU Hopper node.

```bash
export TOKENIZER_PATH=/path/to/tokenizer
export DATA_PATH="1.0 /path/to/train_text_document"

bash examples/megatron/qwen3_30b_a3b/train.sh infiepflow
```

By default, the recipe trains a 20-layer Qwen3-30B-A3B configuration from random initialization for 30 steps and logs TFLOP/s per GPU. Set `STEPS` to change the training length. The launcher selects NCCL and the Python packages from the build prefix. [Qwen3-30B-A3B recipe](examples/megatron/qwen3_30b_a3b/README.md) · [Moonlight-16B recipe](examples/megatron/moonlight_16b/README.md)

### Compare against Megatron

With the same tokenizer and dataset, use `baseline` for Megatron routing with DeepEP v2 and `force` to enable forced load balancing. Both model launchers accept these modes.

```bash
bash examples/megatron/qwen3_30b_a3b/train.sh baseline
bash examples/megatron/qwen3_30b_a3b/train.sh force
```

## How it works

Token dispatch and combine can remain bottlenecks even when expert compute is balanced. DeepEP deduplicates transfers by destination rank, so a token can be sent once to a rank that hosts several of its selected experts.

- **Online planner.** The GPU planner uses this property to choose replica placements and token assignments for each layer and microbatch. Its domain-based candidates start from two logical domains within the EP group, each hosting a complete expert set, so more routes can stay within their source domain. The planner repairs rank overloads, scores feasible routes by the busiest send or receive endpoint, and keeps a compute-balanced fallback under the same replica budget.
- **Fine-grained replica execution.** Master experts can start their grouped GEMMs while replica weights are being copied. Replicas join the computation as their weights become ready. Replica weight and gradient buffers are reused across layers.

![Interleaved 1F1B pipeline schedule with replica weight synchronization and gradient reduction](figures/pp_schedule.png)

The diagram shows the InfiX-V1 interleaved 1F1B design with PP=4 and VPP=3. The single-node recipes in this release use PP=1. [InfiX-V1 technical report, Figure 7](https://arxiv.org/html/2611.41324#S3.F7)

## Documentation

| Task | Reference |
| --- | --- |
| Run a training recipe | [Qwen3-30B-A3B](examples/megatron/qwen3_30b_a3b/README.md) · [Moonlight-16B](examples/megatron/moonlight_16b/README.md) |
| Enable InfiEPFlow in an existing launch | [Megatron-LM integration](#enable-infiepflow-in-a-megatron-lm-launch) |
| Call the planner directly | [Python interface](#python-interface) |
| Look up launch flags | [Configuration](#configuration) |
| Find source and tests | [Repository layout](#repository-layout) |

### Enable InfiEPFlow in a Megatron-LM launch

Use the patched Megatron-LM checkout. Append the following arguments to a BF16 MoE training recipe with TP, CP, and expert TP set to 1. Set `--expert-model-parallel-size` to the EP size of your run. [Python and NCCL paths](#python-interface)

```bash
INFIEPFLOW_ARGS=(
    --moe-infiepflow
    --moe-infiepflow-weight-overlap
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep_v2
    --moe-grouped-gemm
    --use-distributed-optimizer
    --moe-expert-capacity-factor -1
    --accumulate-allreduce-grads-in-fp32
    # Selective MoE recomputation is common in pretraining and can improve InfiEPFlow's speedup.
    --recompute-granularity selective
    --recompute-modules moe
)
```

A capacity factor of `-1` enables dropless routing. The last two flags enable selective MoE recomputation, as used in the benchmarks. To retain MoE activations from forward, omit those flags. Backward then overlaps replica weight reloads with master dgrad and wgrad. Each replica dgrad waits for its own weights.

### Python interface

The planner takes the router's logical expert IDs and returns the physical routes and placement metadata. Add `build/env/python` to `PYTHONPATH` and `build/env/nccl/lib` to `LD_LIBRARY_PATH`, using your installation prefix if it differs. [Planner source](infiepflow/planner/planner.py)

On every rank in the initialized NCCL `ep_group`, create one planner and reuse it for inputs of the same shape. `num_experts` is the total number of logical experts. `logical_topk` is the local contiguous CUDA `torch.int64` tensor of shape `[tokens_per_rank, topk]`.

```python
from infiepflow.planner import Planner, PlannerConfig

tokens, topk = logical_topk.shape
config = PlannerConfig(
    ranks=ep_group.size(), experts=num_experts, tokens=tokens, topk=topk,
    max_load_cap=1.03,
)
planner = Planner(config, group=ep_group, device=logical_topk.device)
try:
    plan = planner(logical_topk)
    physical_topk = plan.physical
    physical_to_logical = plan.reverse
    physical_token_counts = plan.slot_counts
finally:
    planner.close()  # Close before destroying the EP group.
```

`physical_topk` has the same shape as `logical_topk`. The reverse map and EP-wide token counts are indexed by physical slot, including both master and replica slots. Each call returns a `SavedPlan` that can be retained for recomputation.

The Megatron training integration binds expert weight and gradient buffers, reuses the plan during recomputation, and schedules replica weight copies and gradient reduction around expert compute. The integration hooks are in the [Megatron patch](patches/megatron/0003-infiepflow-integration.patch).

### Configuration

The example launchers accept additional Megatron arguments after the mode.

| Megatron argument | Effect |
| --- | --- |
| `--moe-infiepflow` | Enables online replica placement and token assignment, replica weight synchronization, and replica gradient reduction. |
| `--moe-infiepflow-weight-overlap` | Overlaps replica weight copies with expert GEMMs. Each replica's forward GEMM and dgrad wait for its own weights. Required with `--moe-infiepflow`. |
| `--moe-infiepflow-max-load-cap` | Sets the planner's per-rank compute cap relative to the EP group mean. The default is `1.03`. The planner rounds up to a whole number of token-expert assignments. |
| `--moe-infiepflow-inter-node-cost` | Reserved for inter-node scoring. The default is `3.0`. Single-node scores are independent of this setting. |

### Repository layout

```text
.
├── 3rdparty/                  # Pinned upstream submodules
│   ├── DeepEP/
│   ├── Megatron-LM/
│   └── NCCL/
├── csrc/                      # C++ and CUDA implementations
│   ├── common/                # Shared utilities and registered memory
│   ├── gemm/                  # Grouped GEMM and PyTorch tensor bindings
│   ├── grad_reduce/           # Intra-node replica gradient reduction
│   ├── overlap/               # Replica weight-copy scheduling and kernels
│   └── planner/               # Replica placement, token assignment, and repair
├── infiepflow/                 # Python runtime and interfaces
│   ├── communication/        # Weight copy and gradient communication
│   ├── gemm/                  # Packed expert GEMMs and MLP
│   ├── integrations/megatron/ # DeepEP v2 dispatch and recomputation hooks
│   ├── overlap/               # Weight-copy and expert compute orchestration
│   ├── planner/               # Public planner API and dispatch counts
│   ├── storage/               # Replica buffers and saved-plan storage
│   ├── native.py              # Native extension loading
│   └── runtime.py             # Training runtime and lifecycle hooks
├── patches/                   # Megatron-LM and DeepEP patches
├── examples/megatron/         # Training recipes and launch scripts
│   ├── moonlight_16b/
│   └── qwen3_30b_a3b/
├── tests/
│   ├── distributed/           # Multi-rank and Megatron integration checks
│   └── single_gpu/             # Single-GPU expert compute and scheduling checks
├── scripts/patch.sh           # Apply dependency patches
├── build.sh                   # Build NCCL, DeepEP, and InfiEPFlow
└── setup.py                   # Define the InfiEPFlow wheel and native extensions
```

## Future releases

Future open-source releases will include the communication kernels, planner, and Megatron-LM integration for inter-node EP, as well as the interleaved 1F1B schedule for VPP. They will also include chunked gradient reduction for runs that enable both tensor parallelism (TP) and context parallelism (CP), along with updates to the communication library.

## Acknowledgement

InfiEPFlow's online expert load balancing is inspired by UltraEP and MoonEP.

Its token dispatch and combine paths build on the low-level communication kernels in DeepEP v2.

We thank the authors and contributors of all three projects.

- [UltraEP](https://github.com/Dots-Infra/UltraEP)
- [MoonEP](https://github.com/MoonshotAI/MoonEP)
- DeepEP v2. Chenggang Zhao et al., *DeepEP: an efficient expert-parallel communication library* (2025). [Pinned revision](https://github.com/deepseek-ai/DeepEP/tree/01dc3aaac82068020353dce2c302e38153c0bfaa)
