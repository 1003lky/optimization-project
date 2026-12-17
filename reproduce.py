"""Reproduce the 400-timestep MNIST study using the original training routines."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
STAGES = ("prepare", "tune", "train", "probe", "reference", "sample", "collect", "analyze")


def run(script, *arguments):
    cmd = [sys.executable, str(SRC / script), *map(str, arguments)]
    print("Running", script, *arguments, flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def smoke():
    """Verify the model, schedule, four-way gradient decomposition and signs on CPU."""
    import numpy as np
    import torch
    from torch.nn.utils import parameters_to_vector
    from collect400 import counts
    from train400 import SerialMNIST, group_batch, schedule
    from pilot_data import epsilon_loss, make_rng

    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = SerialMNIST(n_steps=400)
    params = tuple(model.parameters())
    assert sum(x.numel() for x in params) == 1_623_169
    coefficients = schedule("cpu")
    assert coefficients.shape == (400,) and (coefficients[:-1] > coefficients[1:]).all()
    synthetic = torch.randint(256, (64, 1, 28, 28), dtype=torch.uint8)
    offsets = torch.arange(4).repeat_interleave(16) * 100
    batch = group_batch(synthetic, coefficients, make_rng(12017, "cpu"), offsets)
    assert torch.equal(batch[1] // 100, offsets // 100)

    def gradient(data):
        loss = epsilon_loss(model, data).mean()
        return parameters_to_vector(torch.autograd.grad(loss, params))

    groups = torch.stack(
        [gradient(tuple(x[start : start + 16] for x in batch)) for start in range(0, 64, 16)]
    )
    full = gradient(batch)
    error = (groups.mean(dim=0) - full).norm() / full.norm()
    assert error.item() < 1e-4
    gram = groups.double() @ groups.double().T
    values = np.array([gram[torch.triu_indices(4, 4).unbind()].tolist()])
    assert np.isfinite(values).all()
    observed = counts(values)
    assert observed["events"] == int(torch.triu(gram < 0, diagonal=1).sum())
    print(f"CPU smoke passed. Relative gradient error {error.item():.2e}.")


def execute(stage):
    if stage == "prepare":
        run("prepare_data.py")
    elif stage == "tune":
        for task in range(12):
            run("tune_standard.py", "tune", task)
        run("tune_standard.py", "rates")
    elif stage == "reference":
        from training import config
        from fid5k import reference
        from mnist_features import fit_or_load

        config()
        fit_or_load(ROOT / "data", ROOT / "weights" / "classifier.pt", "cuda")
        reference()
    elif stage in ("train", "probe", "sample"):
        script = {"train": "train400.py", "probe": "probe400.py", "sample": "standard_quality.py"}[
            stage
        ]
        for task in range(12):
            run(script, task)
    elif stage == "collect":
        run("collect400.py", "ddpm400")
    elif stage == "analyze":
        run("analyze400.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "smoke", *STAGES))
    stage = parser.parse_args().stage
    if stage == "smoke":
        smoke()
        return
    if stage in ("all", "tune", "train", "probe", "reference", "sample"):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA is required for this stage. For a CPU-only check use: python reproduce.py smoke"
            )
    for action in STAGES if stage == "all" else (stage,):
        execute(action)


if __name__ == "__main__":
    main()
