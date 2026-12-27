"""Compare CPU logits and gradients to pinned NeMo test fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import torch

from dory2_transformers import Dory2Config, Dory2ForCausalLM

SOURCE = (
    "https://raw.githubusercontent.com/NVIDIA-NeMo/Automodel/"
    "528f84e41af599792b72db0fe3a263c61d85d90d/tests/unit_tests/models/dory2/fixtures/"
)
SHA256 = {
    "reference.json": "54e7bfd8041dede0869afac773c234c8da983ef192deb4eda213cff01b8690e0",
    "reference.npz": "2095c994fa7eab05f1060454fa1bc8fdb3eccc9730d69fb4de3d80fb29747039",
}
# Match NeMo's test_matches_the_reference_goldens thresholds for relative L2.
LOGIT_LIMIT = 1e-4
GRADIENT_LIMIT = 2e-3


def load_reference(folder, download):
    for name, expected in SHA256.items():
        if download:
            with urlopen(SOURCE + name, timeout=30) as response:
                (folder / name).write_bytes(response.read())
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the pinned NeMo fixture")
    meta = json.loads((folder / "reference.json").read_text())
    with np.load(folder / "reference.npz", allow_pickle=False) as archive:
        tensors = {name: torch.from_numpy(array) for name, array in archive.items()}
    return meta, tensors


def compare(name, actual, expected, limit):
    if actual is None:
        raise AssertionError(f"{name} missing")
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape {actual.shape} differs from {expected.shape}")
    delta = actual.detach().double() - expected.double()
    error = (delta.norm() / expected.double().norm()).item()
    ok = error < limit  # Also rejects non-finite errors.
    print(f"{'PASS' if ok else 'FAIL'} {name:<61} relative L2 {error:.3e}  max abs {delta.abs().max():.3e}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, help="Use a local NeMo fixture directory instead of downloading.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    with TemporaryDirectory() as temp:
        meta, ref = load_reference(args.fixtures or Path(temp), download=args.fixtures is None)
    weights = {name.removeprefix("weight/"): tensor for name, tensor in ref.items() if name.startswith("weight/")}
    samples = ref["input_ids"].split(meta["lengths"])
    print(f"CPU | torch {torch.__version__} | {len(weights)} weights | lengths {meta['lengths']}")
    failed = []
    for loops in meta["loop_counts"]:
        fields = dict(meta["config"], n_recurrent_loops=loops)
        if fields.pop("model_type") != Dory2Config.model_type:
            raise AssertionError("Unexpected model type")
        config = Dory2Config(**fields, attn_implementation="eager", use_cache=False)
        model = Dory2ForCausalLM(config).double().eval()
        model.load_state_dict(weights, strict=True)
        # Each document starts with clean convolution, GDP, and attention state.
        logits = torch.cat([model(input_ids=ids[None], use_cache=False).logits[0] for ids in samples])
        name = f"logits/{loops}"
        if not compare(name, logits, ref[name], LOGIT_LIMIT):
            failed.append(name)
        (logits * ref["cotangent"].double()).sum().backward()
        for key in meta["gradients"]:
            name = f"grad/{loops}/{key}"
            if not compare(name, model.get_parameter(key).grad, ref[name], GRADIENT_LIMIT):
                failed.append(name)
    if failed:
        raise AssertionError(f"NeMo parity failed for {', '.join(failed)}")
    print(f"NeMo parity passed for loop counts {meta['loop_counts']} and {len(meta['gradients'])} gradients each.")


if __name__ == "__main__":
    main()
