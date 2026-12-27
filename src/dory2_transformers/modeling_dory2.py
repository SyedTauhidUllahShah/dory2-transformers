# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Copyright contributors to the vLLM project.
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
#
# Adapted from NVIDIA-NeMo/Automodel's Dory2 reference and layers:
# https://github.com/NVIDIA-NeMo/Automodel/blob/main/tests/unit_tests/models/dory2/fixtures/generate_reference.py
# https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/components/models/dory2/layers.py

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, find_packed_sequence_indices
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel, slice_logits_to_keep
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from .configuration_dory2 import Dory2Config


class Dory2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        Dory2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Dory2MLP(nn.Module):
    def __init__(self, config: Dory2Config):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.down_proj(self.act_fn(self.up_proj(hidden_states)))


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class Dory2Attention(nn.Module):
    """Grouped-query attention without positional embeddings. Each loop uses a separate cache slot."""

    def __init__(self, config: Dory2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        layer_idx: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        head_shape = (*input_shape, -1, self.head_dim)
        query = self.q_proj(hidden_states).view(head_shape).transpose(1, 2)
        key = self.k_proj(hidden_states).view(head_shape).transpose(1, 2)
        value = self.v_proj(hidden_states).view(head_shape).transpose(1, 2)

        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx if layer_idx is None else layer_idx)

        # Eager softmax uses fp32. Keep fully padded rows finite when the mask is fp64.
        if attention_mask is not None and attention_mask.dtype == torch.float64:
            attention_mask = attention_mask.clamp_min(torch.finfo(torch.float32).min)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        output, weights = attention_interface(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            **kwargs,
        )
        return self.o_proj(output.reshape(*input_shape, -1).contiguous()), weights


class Dory2GatedGroupRMSNorm(nn.Module):
    """Each key head shares an RMS statistic across its value heads, after the SiLU gate."""

    def __init__(self, width: int, num_groups: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.num_groups = num_groups
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        gated = hidden_states.to(dtype) * F.silu(gate.to(dtype))
        grouped = gated.unflatten(-1, (self.num_groups, -1))
        normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        return (normalized.flatten(-2) * self.weight.to(dtype)).to(hidden_states.dtype)


class Dory2GatedDeltaProduct(nn.Module):
    """One decay and multiple ordered delta writes per token, followed by a single query."""

    def __init__(self, config: Dory2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_steps = config.linear_num_householder
        self.num_key_heads = config.linear_num_key_heads
        self.num_value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.groups = self.num_value_heads // self.num_key_heads
        key_dim = self.num_key_heads * self.key_head_dim
        value_dim = self.num_value_heads * self.value_head_dim
        self.conv_splits = (self.num_steps * value_dim, self.num_steps * key_dim, key_dim)
        conv_dim = sum(self.conv_splits)

        self.v_proj = nn.Linear(config.hidden_size, self.conv_splits[0], bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.conv_splits[1], bias=False)
        self.q_proj = nn.Linear(config.hidden_size, key_dim, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, config.linear_conv_kernel_dim, groups=conv_dim, bias=False)
        self.a_proj = nn.Linear(config.hidden_size, self.num_value_heads, bias=False)
        self.b_proj = nn.Linear(config.hidden_size, self.num_steps * self.num_value_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.num_value_heads))
        self.dt_bias = nn.Parameter(torch.ones(self.num_value_heads))
        self.z_proj = nn.Linear(config.hidden_size, value_dim, bias=False)
        self.norm = Dory2GatedGroupRMSNorm(value_dim, self.num_key_heads, config.rms_norm_eps)
        self.out_proj = nn.Linear(value_dim, config.hidden_size, bias=False)

    def _chunk(self, query, key, value, beta, log_decay, state, sequence_ids=None):
        # Head-major layout. Each group of value heads reads the same query and key.
        query = query.transpose(1, 2).repeat_interleave(self.groups, dim=1)
        key = key.flatten(1, 2).transpose(1, 2).repeat_interleave(self.groups, dim=1)
        value = value.flatten(1, 2).transpose(1, 2).to(state.dtype)
        beta = beta.flatten(1, 2).transpose(1, 2).to(state.dtype).unsqueeze(-1)
        if query.shape[2] == 1 and sequence_ids is None:
            state = state * log_decay.exp().transpose(1, 2).unsqueeze(-1)
            for step in range(self.num_steps):
                k = key[:, :, step : step + 1]
                delta = beta[:, :, step : step + 1] * (value[:, :, step : step + 1] - k @ state)
                state = state + k.transpose(-1, -2) * delta
            return (query @ state).transpose(1, 2), state

        # All writes of a token share the same cumulative decay. The decay between writes
        # i and j is exp(g_i - g_j). Mask future writes before exp to avoid overflow.
        cumulative = log_decay.transpose(1, 2).cumsum(-1)
        writes = cumulative.repeat_interleave(self.num_steps, dim=-1)
        distance = writes.unsqueeze(-1) - writes.unsqueeze(-2)
        decay = distance.tril().exp().tril()
        carry = cumulative.exp()
        if sequence_ids is not None:
            # The leading id is the document that supplied the incoming state. A document
            # boundary resets both that state and all earlier writes in this chunk.
            documents = sequence_ids[:, None, 1:]
            carry = carry.masked_fill(documents != sequence_ids[:, None, :1], 0)
            write_ids = documents.repeat_interleave(self.num_steps, dim=-1)
            decay = decay.masked_fill(write_ids.unsqueeze(-1) != write_ids.unsqueeze(-2), 0)

        # Solve for the corrections beta_i * (v_i - k_i @ state_before_i) within this
        # chunk. Each correction depends only on earlier ones through the key dot products.
        system = (key @ key.transpose(-1, -2)) * decay * beta
        residual = value - (key @ state) * carry.repeat_interleave(self.num_steps, dim=-1).unsqueeze(-1)
        delta = torch.linalg.solve_triangular(system, beta * residual, upper=False, unitriangular=True)

        # Read after the last write of each token. Only the final state crosses chunk boundaries.
        scores = (query @ key.transpose(-1, -2)) * decay[:, :, self.num_steps - 1 :: self.num_steps]
        output = (query @ state) * carry.unsqueeze(-1) + scores @ delta
        final = state * carry[..., -1:, None] + key.transpose(-1, -2) @ (decay[..., -1, :, None] * delta)
        return output.transpose(1, 2), final

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        layer_idx: int | None = None,
        sequence_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        # Each invocation of a shared recurrent layer has its own logical cache slot.
        layer_idx = self.layer_idx if layer_idx is None else layer_idx
        state = cache.get_recurrent_state(layer_idx) if cache is not None else None
        if state is None:
            state = hidden_states.new_zeros(
                batch, self.num_value_heads, self.key_head_dim, self.value_head_dim, dtype=dtype
            )
        elif torch.is_grad_enabled():
            # Updating a cache in place must not overwrite an input saved for backward.
            state = state.clone()

        if attention_mask is not None:
            padding = ~attention_mask.bool().unsqueeze(-1)
            hidden_states = hidden_states.masked_fill(padding, 0)

        # The checkpoint stores depthwise filters in V, K, Q order, with every V and K
        # projected once per Householder step. The cache stores the inputs to the filter.
        mixed = torch.cat([self.v_proj(hidden_states), self.k_proj(hidden_states), self.q_proj(hidden_states)], dim=-1)
        mixed = mixed.transpose(1, 2)
        width = self.conv1d.kernel_size[0]
        if cache is not None:
            mixed = cache.update_conv_state(mixed, layer_idx, conv_kernel_size=width)
        mixed = F.pad(mixed, (length + width - 1 - mixed.shape[-1], 0))
        if sequence_ids is None:
            mixed = self.conv1d(mixed)
        else:
            # Drop taps from a previous document, even when the document is shorter than the filter.
            windows = F.pad(sequence_ids, (width - 1, 0), value=-1).unfold(-1, width, 1)
            same_document = windows == sequence_ids.unsqueeze(-1)
            mixed = (mixed.unfold(-1, width, 1) * same_document[:, None] * self.conv1d.weight).sum(-1)
            sequence_ids = F.pad(sequence_ids, (1, 0))
        mixed = F.silu(mixed).transpose(1, 2)
        value, key, query = mixed.split(self.conv_splits, dim=-1)
        value = value.view(batch, length, self.num_steps, self.num_value_heads, self.value_head_dim)
        key = key.view(batch, length, self.num_steps, self.num_key_heads, self.key_head_dim).to(dtype)
        query = query.view(batch, length, self.num_key_heads, self.key_head_dim).to(dtype)
        key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
        query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6) * self.key_head_dim**-0.5
        log_decay = -self.A_log.to(dtype).exp() * F.softplus(
            self.a_proj(hidden_states).to(dtype) + self.dt_bias.to(dtype)
        )
        beta = self.b_proj(hidden_states).sigmoid().view(batch, length, self.num_steps, self.num_value_heads)
        if attention_mask is not None:
            log_decay = log_decay.masked_fill(padding, 0)
            beta = beta.masked_fill(padding.unsqueeze(-1), 0)

        # Keep the triangular system small regardless of prompt length. Only speculative
        # decoding needs the individual states at the end of a chunk for rollback.
        keep = cache.get_recurrent_states_to_keep(layer_idx) if cache is not None else 0
        outputs, history = [], []
        start = 0
        while start < length:
            end = min(start + 16, length - keep) if start < length - keep else start + 1
            output, state = self._chunk(
                query[:, start:end],
                key[:, start:end],
                value[:, start:end],
                beta[:, start:end],
                log_decay[:, start:end],
                state,
                sequence_ids[:, start : end + 1] if sequence_ids is not None else None,
            )
            outputs.append(output)
            if keep and end >= length - keep:
                history.append(state)
            start = end
        if cache is not None:
            cache.update_recurrent_state(history or state, layer_idx)
        output = torch.cat(outputs, dim=1).flatten(-2).to(value.dtype)
        return self.out_proj(self.norm(output, self.z_proj(hidden_states)))


class Dory2ZeroInitLinear(nn.Linear):
    """Marks the conditioning heads that start at zero in Dory2PreTrainedModel._init_weights."""


class Dory2LoopConditioner(nn.Module):
    """Embed progress and compute budget once per forward, including the output block."""

    def __init__(self, config: Dory2Config):
        super().__init__()
        dim = config.loop_conditioning_hidden_size
        self.max_loops = config.loop_conditioning_max_loops
        self.half_dim = dim // 2
        # Preserve the checkpoint's numbered projections (mlp.0 and mlp.2).
        self.mlp = nn.ModuleList([nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, dim)])

    def forward(self, num_loops: int) -> torch.Tensor:
        if num_loops < 1:
            raise ValueError(f"num_loops must be positive, got {num_loops}")
        weight = self.mlp[0].weight
        # Keep the sinusoidal phases at full precision even with bf16 model weights.
        dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        frequencies = torch.arange(self.half_dim, device=weight.device, dtype=dtype)
        frequencies = torch.exp(-math.log(100.0) * frequencies / self.half_dim)

        # Both the final loop and the output block see progress 1.
        steps = torch.arange(1, num_loops + 2, device=weight.device, dtype=dtype)
        progress = (steps / num_loops).clamp(max=1.0)
        budget = torch.full_like(progress, min(num_loops, self.max_loops) / self.max_loops)
        phases = torch.stack((progress, budget), dim=1).unsqueeze(-1) * frequencies * 100.0
        embedding = torch.cat((phases.cos(), phases.sin()), dim=-1).flatten(1)
        hidden_states = self.mlp[0](embedding.to(weight.dtype))
        return self.mlp[2](self.mlp[1](hidden_states))


class Dory2LoopConditioning(nn.Module):
    """Adapt the normalized mixer input and return the gate for its residual branch."""

    def __init__(self, config: Dory2Config):
        super().__init__()
        dim, hidden = config.loop_conditioning_hidden_size, config.hidden_size
        rank = config.loop_adapter_rank
        self.gamma_head = Dory2ZeroInitLinear(dim, hidden)
        self.beta_head = Dory2ZeroInitLinear(dim, hidden)
        self.gate_head = Dory2ZeroInitLinear(dim, hidden)
        self.adapter_gate = Dory2ZeroInitLinear(dim, rank) if rank else None
        self.down_proj = nn.Linear(hidden, rank, bias=False) if rank else None
        self.up_proj = nn.Linear(rank, hidden, bias=False) if rank else None

    def forward(self, hidden_states: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = (1 + self.gamma_head(cond)) * hidden_states + self.beta_head(cond)
        if self.adapter_gate is not None:
            adapter = self.adapter_gate(cond) * self.down_proj(hidden_states)
            hidden_states = hidden_states + self.up_proj(adapter)
        return hidden_states, 1 + self.gate_head(cond)


class Dory2LoopSeam(nn.Module):
    """Condition the input after the first pass and gate the update after every pass."""

    def __init__(self, config: Dory2Config):
        super().__init__()
        dim, hidden = config.loop_conditioning_hidden_size, config.hidden_size
        self.entry_norm = Dory2RMSNorm(hidden, eps=config.rms_norm_eps)
        self.entry_gamma = Dory2ZeroInitLinear(dim, hidden)
        self.entry_beta = Dory2ZeroInitLinear(dim, hidden)
        self.input_mix = Dory2ZeroInitLinear(dim, hidden) if config.loop_input_mixing else None
        self.exit_gate = Dory2ZeroInitLinear(dim, hidden)

    def entry(self, loop_input: torch.Tensor, input_h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        hidden_states = (1 + self.entry_gamma(cond)) * self.entry_norm(loop_input) + self.entry_beta(cond)
        if self.input_mix is not None:
            hidden_states = hidden_states + self.input_mix(cond) * input_h
        return hidden_states

    def exit(self, state: torch.Tensor, new_state: torch.Tensor, cond: torch.Tensor, loop: int) -> torch.Tensor:
        gate = self.exit_gate(cond) + (1.0 if loop == 0 else 0.0)
        return state + gate * (new_state - state)


class Dory2StateUpdate(nn.Module):
    """Interpolate toward the block output using the loop input from before the entry norm."""

    def __init__(self, config: Dory2Config):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor) -> torch.Tensor:
        step_size = self.proj(loop_input).sigmoid() * F.softplus(self.base_alpha_raw)
        return state + step_size * (new_state - state)


class Dory2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Dory2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.norm = Dory2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = Dory2GatedDeltaProduct(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.mixer = Dory2Attention(config, layer_idx)
        else:
            self.mixer = Dory2MLP(config)
        self.loop_conditioning = Dory2LoopConditioning(config) if layer_idx >= config.n_input_layers else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        linear_attention_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        cache_offset: int = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if self.loop_conditioning is not None:
            hidden_states, gate = self.loop_conditioning(hidden_states, condition)

        layer_idx = self.layer_idx + cache_offset
        if self.layer_type == "full_attention":
            hidden_states, _ = self.mixer(
                hidden_states, attention_mask=attention_mask, cache=cache, layer_idx=layer_idx, **kwargs
            )
        elif self.layer_type == "linear_attention":
            hidden_states = self.mixer(
                hidden_states,
                attention_mask=linear_attention_mask,
                cache=cache,
                layer_idx=layer_idx,
                sequence_ids=sequence_ids,
            )
        else:
            hidden_states = self.mixer(hidden_states)
        if self.loop_conditioning is not None:
            hidden_states = hidden_states * gate
        return residual + hidden_states


class Dory2PreTrainedModel(PreTrainedModel):
    """Shared initialization and attention settings for Dory 2.0."""

    config: Dory2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Dory2DecoderLayer"]
    _supports_flash_attn = False
    _supports_sdpa = True
    _supports_flex_attn = False
    _can_compile_fullgraph = False
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Dory2DecoderLayer,
        "attentions": Dory2Attention,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Dory2GatedDeltaProduct):
            init.zeros_(module.A_log)
            init.ones_(module.dt_bias)
        elif isinstance(module, Dory2ZeroInitLinear):
            init.zeros_(module.weight)
            init.zeros_(module.bias)
        elif isinstance(module, Dory2StateUpdate):
            init.zeros_(module.base_alpha_raw)


def create_dory2_masks(config, inputs_embeds, attention_mask, cache, position_ids=None):
    return {
        "full_attention": create_causal_mask(
            config=config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
        ),
        # A one-token prefill can still be left padding when a prompt is split into chunks.
        "linear_attention": attention_mask[:, -inputs_embeds.shape[1] :].contiguous()
        if attention_mask is not None and attention_mask.ndim == 2
        else None,
    }


class Dory2Model(Dory2PreTrainedModel):
    """Dory 2.0 decoder with a shared recurrent block and per-pass caches."""

    def __init__(self, config: Dory2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([Dory2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.loop_conditioner = Dory2LoopConditioner(config)
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config)
        self.norm_f = Dory2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        n_recurrent_loops: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        n_recurrent_loops (`int`, *optional*):
            Override the number of passes through the recurrent block for this request. Start a new cache
            when changing the loop count since it changes the conditioning of every recurrent layer.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        loops = self.config.n_recurrent_loops if n_recurrent_loops is None else n_recurrent_loops
        if loops < 1:
            raise ValueError("n_recurrent_loops must be positive")
        start = self.config.n_input_layers
        end = start + self.config.n_recurrent_layers
        sequence_ids = None
        cu_seqlens = kwargs.get("cu_seq_lens_q")
        if cu_seqlens is not None and position_ids is None:
            if cache is not None or attention_mask is not None or inputs_embeds.shape[0] != 1:
                raise ValueError("Packed length offsets require a single unpadded row without a cache")
            length = inputs_embeds.shape[1]
            starts = cu_seqlens[:-1].repeat_interleave(cu_seqlens.diff(), output_size=length)
            position_ids = (torch.arange(length, device=inputs_embeds.device) - starts).unsqueeze(0)
        if cache is None and attention_mask is None and position_ids is not None:
            sequence_ids = find_packed_sequence_indices(position_ids)

        if use_cache and cache is None and sequence_ids is None:
            cache = DynamicCache(config=self.config)
        if cache is not None:
            # Physical layers retain their slots. Append independent attention, convolution and GDP states
            # for the second and subsequent passes, never duplicating the shared weights.
            if len(cache.layers) == len(self.layers) and loops > 1 and not cache.get_seq_length():
                recurrent = cache.layers[start:end]
                for _ in range(loops - 1):
                    cache.layers.extend(copy.deepcopy(recurrent))
            if len(cache.layers) != len(self.layers) + (loops - 1) * (end - start):
                raise ValueError("Use a fresh cache when changing n_recurrent_loops")

        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            masks = create_dory2_masks(self.config, inputs_embeds, attention_mask, cache, position_ids)
        layer_kwargs = {
            "attention_mask": masks["full_attention"],
            "linear_attention_mask": masks["linear_attention"],
            "sequence_ids": sequence_ids,
            "cache": cache,
            **kwargs,
        }
        hidden_states = inputs_embeds
        for layer in self.layers[:start]:
            hidden_states = layer(hidden_states, **layer_kwargs)

        conditions = self.loop_conditioner(loops)
        input_hidden_states = state = hidden_states
        for loop in range(loops):
            condition = conditions[loop]
            loop_input = state + input_hidden_states
            hidden_states = loop_input
            if loop > 0:
                hidden_states = self.loop_seam.entry(loop_input, input_hidden_states, condition)
            cache_offset = self.config.n_output_layers + loop * self.config.n_recurrent_layers if loop else 0
            for layer in self.layers[start:end]:
                hidden_states = layer(hidden_states, condition, cache_offset=cache_offset, **layer_kwargs)
            proposed_state = self.state_update(state, hidden_states, loop_input)
            state = self.loop_seam.exit(state, proposed_state, condition, loop)

        hidden_states = state
        for layer in self.layers[end:]:
            hidden_states = layer(hidden_states, conditions[-1], **layer_kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm_f(hidden_states), cache=cache)


class Dory2ForCausalLM(Dory2PreTrainedModel, GenerationMixin):
    """Dory 2.0 decoder with a causal language modeling head."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config: Dory2Config):
        super().__init__(config)
        self.model = Dory2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        n_recurrent_loops: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        n_recurrent_loops (`int`, *optional*):
            Number of passes through the shared block for this request. A cache can only be reused at the same loop count.
        """
        kwargs["n_recurrent_loops"] = n_recurrent_loops
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @staticmethod
    def create_masks_for_generate(config, inputs_embeds, attention_mask, cache, position_ids=None, **kwargs):
        return create_dory2_masks(config, inputs_embeds, attention_mask, cache, position_ids)


__all__ = ["Dory2PreTrainedModel", "Dory2Model", "Dory2ForCausalLM"]
