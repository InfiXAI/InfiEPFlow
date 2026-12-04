# Moonlight-16B single-node training

This example uses eight SM90 GPUs with NVLink, EP8, 20 layers, and MLA. The first layer is dense. The MoE layers use 64 logical experts, top-6 sigmoid routing with expert bias, and a shared expert MLP. The default run trains from random initialization for 30 steps.

Apply the patches and build the environment as shown in the [installation instructions](../../../README.md#installation).

From the repository root, set `TOKENIZER_PATH` to the tokenizer used to prepare your dataset and `DATA_PATH` to a weight followed by the shared prefix of the Megatron `.bin` and `.idx` files.

```bash
export TOKENIZER_PATH=/path/to/tokenizer
export DATA_PATH="1.0 /path/to/train_text_document"
export OUTPUT=/runs/moonlight-ep8
bash examples/megatron/moonlight_16b/train.sh infiepflow
```

The launcher accepts `baseline`, `force` and `infiepflow`. Set `STEPS` or `NUM_LAYERS` to change the run length or model depth. The model arguments live in `config.sh`.
