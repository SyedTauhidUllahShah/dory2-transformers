"""Compare cached BF16 generation with full recomputation on one CUDA device."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from dory2_transformers import register

CHECKPOINT = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
REVISION = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"


def verify_weights(model, repo):
    expected = {}
    for file in repo.glob("*.safetensors"):
        with safe_open(file, framework="pt", device="cpu") as archive:
            expected.update({name: tuple(archive.get_slice(name).get_shape()) for name in archive.keys()})
    actual = {name: tuple(t.shape) for name, t in model.state_dict().items()}
    assert actual == expected
    print(f"{len(expected)} checkpoint tensors matched by name and shape, {model.num_parameters():,} parameters")


def chat(tokenizer, prompts):
    return tokenizer.apply_chat_template(
        [[{"role": "user", "content": prompt}] for prompt in prompts],
        enable_thinking=False,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        padding=True,
    ).to("cuda:0")


@torch.inference_mode()
def check_generation(model, tokenizer, inputs, loops, max_tokens):
    result = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        n_recurrent_loops=loops,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True,
    )
    config = model.config
    assert len(result.cache.layers) == config.num_hidden_layers + (loops - 1) * config.n_recurrent_layers
    continuations = result.sequences[:, inputs.input_ids.shape[1] :]
    print(f"Loops {loops}, {len(result.cache.layers)} cache slots, {tokenizer.batch_decode(continuations)}")
    # Score each continuation separately, without padding or a cache. The last
    # prompt token predicts the first continuation token.
    for row, tokens in enumerate(continuations):
        prompt = inputs.input_ids[row][inputs.attention_mask[row].bool()]
        sequence = torch.cat((prompt, tokens[:-1]))[None]
        logits = model(sequence, use_cache=False, n_recurrent_loops=loops, logits_to_keep=len(tokens)).logits[0]
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(logits.argmax(-1), tokens)
    print(f"All {continuations.numel()} token IDs match uncached greedy decoding.")
    return logits[0].clone()


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This example requires a CUDA device with BF16 support.")
    print(torch.cuda.get_device_name(), torch.__version__)
    register()
    repo = Path(
        snapshot_download(CHECKPOINT, revision=REVISION, allow_patterns=["*.json", "*.jinja", "*.safetensors"])
    )
    tokenizer = AutoTokenizer.from_pretrained(repo, padding_side="left", trust_remote_code=False)
    model, info = AutoModelForCausalLM.from_pretrained(
        repo,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        output_loading_info=True,
        attn_implementation="sdpa",
    )
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), info
    model.eval()
    verify_weights(model, repo)
    inputs = chat(tokenizer, ["What is the capital of France? Answer with just the city name."])
    first = [check_generation(model, tokenizer, inputs, loops, 6) for loops in (1, 2, 3, 4)]
    assert all(not torch.equal(a, b) for a, b in zip(first, first[1:]))
    batch = chat(
        tokenizer,
        [
            "List the integers from 1 through 8 in order, separated by commas.",
            "Reply with the lowercase English alphabet from a to z, separated by spaces. Begin with the letter a.",
        ],
    )
    assert batch.attention_mask.sum(-1).unique().numel() == 2
    check_generation(model, tokenizer, batch, 2, 10)
    print(f"Peak tensor memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
