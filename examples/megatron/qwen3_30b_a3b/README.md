# Qwen3-30B-A3B single-node training

The default run trains a 20-layer Qwen3-30B-A3B configuration from random initialization for 30 steps on eight SM90 GPUs with NVLink. It uses EP8, 128 experts, and top-8 sigmoid routing with expert bias.

Apply the patches and build the environment as shown in the [installation instructions](../../../README.md#installation).

From the repository root, set `TOKENIZER_PATH` to the tokenizer used to prepare your dataset and `DATA_PATH` to a weight followed by the shared prefix of the Megatron `.bin` and `.idx` files.

```bash
TOKENIZER_PATH=/path/to/tokenizer \
DATA_PATH="1.0 /path/to/train_text_document" \
OUTPUT=/runs/qwen3-ep8 \
bash examples/megatron/qwen3_30b_a3b/train.sh infiepflow
```

Use `baseline` for standard routing or `force` for Megatron's forced load balancing. Set `STEPS` or `NUM_LAYERS` to change the run length or model depth.
