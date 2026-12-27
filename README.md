# Dory 2.0 for Transformers

Load [NVIDIA Nemotron Labs Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) once and choose how many times to run its shared block on each call to `generate()`. This independent PyTorch package adds Dory 2.0 to the Transformers Auto classes in your Python process. It works with `trust_remote_code=False`.

## Quick start

Use Python 3.11 or newer in a fresh environment with a CUDA build of PyTorch. The example uses one BF16-capable GPU. The first run downloads NVIDIA's checkpoint, about 8.2 GB. The package pins Transformers 5.27.1 because it uses that version's cache and masking interfaces.

```bash
python -m pip install "dory2-transformers[gpu] @ git+https://github.com/SyedTauhidUllahShah/dory2-transformers.git"
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dory2_transformers import register

register()
checkpoint = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
revision = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint,
    revision=revision,
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
    trust_remote_code=False,
).eval()

messages = [{"role": "user", "content": "What is the capital of France? Answer with just the city name."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True
).to(model.device)

for loops in (1, 2, 4):
    ids = model.generate(**inputs, n_recurrent_loops=loops, max_new_tokens=6, do_sample=False)
    answer = ids[0, inputs.input_ids.shape[1]:]
    print(loops, tokenizer.decode(answer, skip_special_tokens=True))
```

The example printed `Paris` at each depth on a B300. To skip Auto class registration, import `Dory2ForCausalLM` directly from `dory2_transformers` and call its `from_pretrained()` method.

## How depth and caching work

Dory 2.0 combines Gated DeltaProduct linear attention, grouped-query attention and feed-forward layers. The checkpoint has 14 input layers, a shared block of 24 layers and 14 output layers. Four passes through the shared block give 124 layer executions while retaining one set of weights.

| Recurrent passes | Layer executions | Attention layers with stored keys and values |
| ---: | ---: | ---: |
| 1 | 52 | 6 |
| 2 | 76 | 9 |
| 3 | 100 | 12 |
| 4 (checkpoint default) | 124 | 15 |

Each pass keeps its own attention keys and values, causal convolution history and DeltaProduct state. The loop budget affects conditioning from the first pass. Start a fresh cache when changing it. The override leaves the model configuration unchanged.

For packed training inputs, use a single unpadded row with `use_cache=False`. Reset `position_ids` to zero at each document boundary or pass matching cumulative offsets as `cu_seq_lens_q` and `cu_seq_lens_k`. The model isolates attention and resets convolution and recurrent state between documents. When computing a causal loss, mask the first label of each document with `-100` to avoid training across boundaries.

## Reproduce the checks

From a checkout of this repository, run the offline CPU tests and compare with the small [NeMo reference fixture](https://github.com/NVIDIA-NeMo/Automodel/tree/528f84e41af599792b72db0fe3a263c61d85d90d/tests/unit_tests/models/dory2/fixtures).

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python examples/verify_reference.py
```

The reference script downloads two files at a pinned revision and verifies both SHA-256 digests. To run offline, pass `--fixtures PATH` pointing to a directory containing `reference.json` and `reference.npz`.

For the full BF16 checkpoint, run the following with one visible GPU.

```bash
python -m pip install -e ".[gpu]"
python examples/verify_checkpoint.py
```

### Validation results

Tested with Python 3.13, PyTorch 2.14.0+cu132 and Transformers 5.27.1. The GPU checks used a single NVIDIA B300 SXM6 AC.

| Check | Observed result |
| --- | --- |
| CPU tests | 12 passed, including save and reload, beam reordering, chunked decoding, packed inputs, loss and gradients |
| Independent NeMo fixture | All 139 weights loaded. At one and three passes, maximum relative L2 error was 1.63e-6 for logits and 5.46e-5 or less for 11 gradient tensors per depth |
| [Official BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be) | All 774 tensor names and shapes matched, totaling 4,116,202,816 parameters |
| Cached greedy generation | All 8 tokens across one to four passes matched uncached recomputation, including end-of-turn tokens |
| Left-padded batch at two passes | All 20 generated tokens matched separate unpadded recomputations |

The NeMo comparison uses small, randomly initialized weights. The checkpoint checks cover short prompts. Long-context quality, throughput, quantization and speculative decoding have not been evaluated. This package supports the `per_loop` cache mode only.

## Attribution and license

This is an independent implementation of NVIDIA's published architecture. It builds on [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel/tree/528f84e41af599792b72db0fe3a263c61d85d90d/nemo_automodel/components/models/dory2) and [Hugging Face Transformers](https://github.com/huggingface/transformers). The code is distributed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. NVIDIA distributes the [weights and tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) separately under their own terms.
