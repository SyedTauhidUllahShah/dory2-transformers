# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for standalone use with the installed Transformers package.
"""Dory2 model configuration."""

from typing import Literal

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig


@strict
class Dory2Config(PreTrainedConfig):
    r"""Configuration for the Dory 2.0 hybrid recurrent decoder.

    linear_num_value_heads (`int`, *optional*, defaults to 96):
        Number of DeltaProduct value heads.
    linear_value_head_dim (`int`, *optional*, defaults to 32):
        Width of a DeltaProduct value head.
    linear_num_key_heads (`int`, *optional*, defaults to 8):
        Number of key and query heads shared across DeltaProduct value heads.
    linear_key_head_dim (`int`, *optional*, defaults to 64):
        Width of a DeltaProduct key or query head.
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Causal convolution width in the DeltaProduct layers.
    linear_num_householder (`int`, *optional*, defaults to 3):
        Number of successive DeltaProduct updates per token in each linear attention layer.
    n_input_layers (`int`, *optional*, defaults to 14):
        Number of layers before the shared block.
    n_recurrent_layers (`int`, *optional*):
        Number of layers in the shared block. Defaults to all layers between the input and output blocks.
    n_output_layers (`int`, *optional*, defaults to 14):
        Number of layers after the shared block.
    n_recurrent_loops (`int`, *optional*, defaults to 4):
        Number of passes through the shared block. Each pass has its own cache.
    recurrent_kv_cache_mode (`str`, *optional*, defaults to `"per_loop"`):
        Keep independent keys and values for each pass. Other cache modes are unsupported.
    loop_conditioning_hidden_size (`int`, *optional*, defaults to 256):
        Width of the embeddings that encode loop progress and the compute budget.
    loop_conditioning_max_loops (`int`, *optional*, defaults to 4):
        Loop count corresponding to a normalized compute budget of one.
    loop_adapter_rank (`int`, *optional*, defaults to 256):
        Rank of the loop-conditioned adapter in each recurrent and output layer.
    loop_input_mixing (`bool`, *optional*, defaults to True):
        Whether to mix the input block output into the normalized state on subsequent passes.

    ```python
    >>> from dory2_transformers import Dory2Config, Dory2ForCausalLM

    >>> configuration = Dory2Config(n_recurrent_loops=2)
    >>> model = Dory2ForCausalLM(configuration)
    ```
    """

    model_type = "dory2"
    base_model_tp_plan = {"embed_tokens": "embedding_rowwise"}
    keys_to_ignore_at_inference = ["cache"]

    vocab_size: int = 131072
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 52
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    hidden_act: str = "relu2"
    max_position_embeddings: int = 262144
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = 11
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 11
    tie_word_embeddings: bool = False
    attention_dropout: float = 0.0
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    n_input_layers: int = 14
    n_recurrent_layers: int | None = None
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    recurrent_kv_cache_mode: Literal["per_loop"] = "per_loop"
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    layer_types: list[str] | None = None

    def __post_init__(self, **kwargs):
        if self.n_recurrent_layers is None:
            self.n_recurrent_layers = self.num_hidden_layers - self.n_input_layers - self.n_output_layers
        if self.layer_types is None:
            # The checkpoint numbers each mixer (including the MLPs) separately.
            pair = ["linear_attention", "mlp"]
            attention = ["linear_attention", "full_attention", "mlp"]
            layout = (pair * 2 + attention) * 5 + pair * 3 + attention + pair * 4
            self.layer_types = [layout[i % len(layout)] for i in range(self.num_hidden_layers)]
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if self.n_input_layers < 0 or self.n_output_layers < 0 or self.n_recurrent_layers < 1:
            raise ValueError("Dory2 requires a nonempty recurrent block and nonnegative input and output block sizes")
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers:
            raise ValueError("n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers")
        if self.n_recurrent_loops < 1 or self.loop_conditioning_max_loops < 1:
            raise ValueError("n_recurrent_loops and loop_conditioning_max_loops must be positive")
        if self.loop_conditioning_hidden_size < 2 or self.loop_conditioning_hidden_size % 2:
            raise ValueError("loop_conditioning_hidden_size must be a positive even number")
        if self.linear_num_key_heads < 1 or self.linear_num_value_heads < 1:
            raise ValueError("Linear attention head counts must be positive")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        if self.linear_num_householder < 1 or self.linear_conv_kernel_dim < 1:
            raise ValueError("linear_num_householder and linear_conv_kernel_dim must be positive")

    def validate_layer_type(self):
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")
        if set(self.layer_types) - {"linear_attention", "full_attention", "mlp"}:
            raise ValueError("Dory2 layers must be linear_attention, full_attention or mlp")


__all__ = ["Dory2Config"]
