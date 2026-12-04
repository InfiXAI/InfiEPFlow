"""Megatron training entry point for the Qwen3-30B-A3B recipe."""
from functools import partial

from gpt_builders import gpt_builder
from model_provider import model_provider
from pretrain_gpt import forward_step, get_embedding_ranks, train_valid_test_datasets_provider
from megatron.core.enums import ModelType
from megatron.core.utils import init_method_normal
from megatron.training import pretrain
from megatron.training.arguments import core_transformer_config_from_args


def qwen3_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    config = config or core_transformer_config_from_args(args)
    # Use the unscaled initialization standard deviation for the output layer.
    config.output_layer_init_method = init_method_normal(config.init_method_std)
    return gpt_builder(args, pre_process, post_process, vp_stage,
                       config=config, pg_collection=pg_collection)


if __name__ == '__main__':
    train_valid_test_datasets_provider.is_distributed = True
    pretrain(train_valid_test_datasets_provider, partial(model_provider, qwen3_builder),
             ModelType.encoder_or_decoder, forward_step,
             args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
             get_embedding_ranks=get_embedding_ranks)
