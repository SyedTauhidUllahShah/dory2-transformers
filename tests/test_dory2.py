# Licensed under the Apache License, Version 2.0
"""Offline tests for Dory2 on CPU with the public Transformers APIs."""

import copy
import json

import pytest
import torch
from huggingface_hub.errors import StrictDataclassFieldValidationError
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, DynamicCache, StaticCache

from dory2_transformers import Dory2Config, Dory2ForCausalLM, Dory2Model, register


@pytest.fixture(scope="module", autouse=True)
def single_threaded_cpu():
    # Tiny depthwise convolutions are much faster without a large thread pool.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def model():
    config = Dory2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=5,
        layer_types=["linear_attention", "full_attention", "linear_attention", "mlp", "mlp"],
        n_input_layers=1,
        n_recurrent_layers=3,
        n_output_layers=1,
        n_recurrent_loops=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=6,
        linear_num_householder=3,
        linear_conv_kernel_dim=4,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        lm = Dory2ForCausalLM(config).eval()
        # The default zero exit gate would hide errors in every pass after the first.
        with torch.no_grad():
            lm.model.loop_seam.exit_gate.bias.fill_(0.5)
            lm.model.loop_seam.exit_gate.weight.normal_(std=0.1)
        yield lm


def test_unsupported_cache_mode_is_rejected():
    with pytest.raises(StrictDataclassFieldValidationError, match="recurrent_kv_cache_mode"):
        Dory2Config(recurrent_kv_cache_mode="last_loop")


@torch.no_grad()
def test_auto_round_trip_without_remote_code(model, tmp_path):
    register()  # Repeated registration should be safe in a notebook.
    register()
    ids = torch.tensor([[3, 4, 5, 6]])
    options = {"local_files_only": True, "trust_remote_code": False}
    for original, auto_class, expected_class, field in (
        (model, AutoModelForCausalLM, Dory2ForCausalLM, "logits"),
        (model.model, AutoModel, Dory2Model, "last_hidden_state"),
    ):
        path = tmp_path / expected_class.__name__
        original.save_pretrained(path)
        assert "auto_map" not in json.loads((path / "config.json").read_text())
        assert not list(path.glob("*.py"))
        config = AutoConfig.from_pretrained(path, **options)
        assert isinstance(config, Dory2Config)
        assert config.layer_types == original.config.layer_types
        restored = auto_class.from_pretrained(path, attn_implementation="eager", **options)
        assert isinstance(restored, expected_class)
        torch.testing.assert_close(restored(ids, use_cache=False)[field], original(ids, use_cache=False)[field])


@torch.no_grad()
def test_loop_override_matches_identical_weights_with_fixed_budget(model):
    ids = torch.tensor([[3, 4, 5, 6]])
    fixed_config = copy.deepcopy(model.config)
    fixed_config.n_recurrent_loops = 4
    fixed = Dory2ForCausalLM(fixed_config).eval()
    fixed.load_state_dict(model.state_dict(), strict=True)
    default = model(ids, use_cache=False).logits
    result = model(ids, n_recurrent_loops=4, use_cache=False, output_attentions=True)
    torch.testing.assert_close(result.logits, fixed(ids, use_cache=False).logits)
    assert not torch.allclose(result.logits, default)
    assert len(result.attentions) == 4  # One full-attention layer per pass.
    generation = {"max_new_tokens": 3, "do_sample": False}
    actual = model.generate(ids, n_recurrent_loops=4, use_cache=True, **generation)
    expected = fixed.generate(ids, use_cache=False, **generation)
    torch.testing.assert_close(actual, expected)
    assert model.config.n_recurrent_loops == 2
    torch.testing.assert_close(model(ids, use_cache=False).logits, default)
    with pytest.raises(ValueError, match="n_recurrent_loops"):
        model(ids, n_recurrent_loops=0)


def test_causal_loss_backpropagates_through_shared_block(model):
    ids = torch.arange(3, 21).reshape(2, 9)
    output = model.train()(ids, labels=ids, use_cache=False)
    expected = torch.nn.functional.cross_entropy(output.logits[:, :-1].transpose(1, 2), ids[:, 1:])
    torch.testing.assert_close(output.loss, expected)
    output.loss.backward()
    for parameter in (
        model.model.layers[1].mixer.q_proj.weight,
        model.model.layers[2].mixer.A_log,
        model.model.loop_seam.entry_norm.weight,
        model.model.state_update.base_alpha_raw,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all() and parameter.grad.count_nonzero() > 0


@pytest.mark.parametrize("cache_class", [DynamicCache, StaticCache])
@pytest.mark.parametrize("loops", [1, 4])
@torch.no_grad()
def test_cached_chunks_match_full_forward(model, cache_class, loops):
    ids = torch.arange(3, 45).reshape(2, 21)
    config = model.config
    options = {"max_cache_len": 32} if cache_class is StaticCache else {}
    cache = cache_class(config=config, **options)
    full = model(ids, n_recurrent_loops=loops, use_cache=False).logits
    chunks = []
    # Prefill shorter than the convolution, then cross a GDP chunk boundary and decode.
    for tokens in ids.split([2, 17, 1, 1], dim=1):
        output = model(tokens, cache=cache, n_recurrent_loops=loops, use_cache=True)
        assert output.cache is cache
        chunks.append(output.logits)
    torch.testing.assert_close(torch.cat(chunks, dim=1), full, rtol=1e-4, atol=1e-5)
    assert cache.get_seq_length() == ids.shape[1]
    assert len(cache.layers) == config.num_hidden_layers + (loops - 1) * config.n_recurrent_layers
    with pytest.raises(ValueError, match="fresh cache"):
        model(ids[:, :1], n_recurrent_loops=2, cache=cache)


@pytest.mark.parametrize("length", [1, 7])
def test_delta_product_matches_sequential_writes_and_gradients(model, length):
    """Check the chunk solver against an explicit recurrence starting from nonzero state."""
    c = model.config
    key_heads, value_heads = c.linear_num_key_heads, c.linear_num_value_heads
    key_dim, value_dim = c.linear_key_head_dim, c.linear_value_head_dim
    steps = c.linear_num_householder
    query = torch.randn(2, length, key_heads, key_dim, dtype=torch.float64)
    key = torch.randn(2, length, steps, key_heads, key_dim, dtype=torch.float64)
    key = torch.nn.functional.normalize(key, dim=-1)
    value = torch.randn(2, length, steps, value_heads, value_dim, dtype=torch.float64)
    beta = torch.rand(2, length, steps, value_heads, dtype=torch.float64)
    decay = -torch.rand(2, length, value_heads, dtype=torch.float64)
    state = torch.randn(2, value_heads, key_dim, value_dim, dtype=torch.float64)
    inputs = tuple(x.requires_grad_() for x in (query, key, value, beta, decay, state))
    actual = model.model.layers[0].mixer._chunk(*inputs)
    outputs = []
    for token in range(length):
        state = state * decay[:, token].exp()[..., None, None]
        for step in range(steps):
            k = key[:, token, step].repeat_interleave(value_heads // key_heads, dim=1)
            error = value[:, token, step] - torch.einsum("bhk,bhkv->bhv", k, state)
            update = torch.einsum("bhk,bhv->bhkv", k, error)
            state = state + beta[:, token, step, :, None, None] * update
        q = query[:, token].repeat_interleave(value_heads // key_heads, dim=1)
        outputs.append(torch.einsum("bhk,bhkv->bhv", q, state))
    expected = (torch.stack(outputs, dim=1), state)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
    probes = tuple(torch.randn_like(x) for x in expected)
    actual_grad = torch.autograd.grad(actual, inputs, grad_outputs=probes)
    expected_grad = torch.autograd.grad(expected, inputs, grad_outputs=probes)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-10, atol=1e-11)


@torch.no_grad()
def test_packed_documents_match_individual_forwards(model):
    # Include short documents, a boundary at token 16, and a final singleton.
    lengths = [11, 3, 2, 1]
    ids = torch.arange(3, 3 + sum(lengths))[None]
    parts = [model(doc, use_cache=False).logits for doc in ids.split(lengths, dim=1)]
    positions = torch.cat([torch.arange(length) for length in lengths])[None]
    offsets = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
    for kwargs in ({"position_ids": positions}, {"cu_seq_lens_q": offsets, "cu_seq_lens_k": offsets}):
        packed = model(ids, use_cache=False, **kwargs)
        torch.testing.assert_close(packed.logits, torch.cat(parts, dim=1), rtol=1e-4, atol=1e-5)


@torch.no_grad()
def test_left_padding_and_beam_reorder_match_unpadded_prompts(model):
    ids = torch.tensor([[0, 0, 3, 4], [5, 6, 7, 8]])
    mask = ids.ne(0).long()
    # The first row has no valid tokens in the first chunk.
    cache = model(ids[:, :1], attention_mask=mask[:, :1], use_cache=True).cache
    cache = model(ids[:, 1:], attention_mask=mask, cache=cache, use_cache=True).cache
    order = torch.tensor([1, 0, 1])
    cache.reorder_cache(order)
    tokens = torch.tensor([[9], [10], [11]])
    next_mask = torch.cat([mask[order], torch.ones_like(tokens)], dim=1)
    actual = model(tokens, cache=cache, attention_mask=next_mask).logits
    for row, source in enumerate(order):
        prompt = ids[source, mask[source].bool()]
        sequence = torch.cat([prompt, tokens[row]])[None]
        expected = model(sequence, use_cache=False).logits
        torch.testing.assert_close(actual[row, -1], expected[0, -1], rtol=1e-4, atol=1e-5)
