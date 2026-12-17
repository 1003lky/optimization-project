"""Held-out nested batch sign checks, stratified by the same four intervals as training."""

import argparse
import hashlib
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector
from train400 import ROOT, STEPS, RUNS, SerialMNIST, PILOT, schedule, config, group_batch
from training import graph_function, make_rng
from pilot_data import epsilon_loss, load_digits

SIZES = (16, 64, 256)
PIECES = (16, 48, 192)
REPS = 256
DRAW_SEED = 6104773


def run(task):
    config()
    method, seed = RUNS[task]
    folder = ROOT / "probes" / f"{method}-s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    val = load_digits(PILOT / "data", "cuda")[2]
    ab = schedule("cuda")
    offsets = torch.arange(4, device="cuda").repeat_interleave(256) * 100
    model = SerialMNIST(n_steps=400).cuda().eval()
    params = tuple(model.parameters())

    def grad(data):
        return parameters_to_vector(
            torch.autograd.grad(epsilon_loss(model, data).mean(), params)
        ).detach()

    warm = group_batch(val, ab, make_rng(420107, "cuda"), offsets)
    graphs = {n: graph_function(grad, tuple(v[:n] for v in warm)) for n in PIECES}
    upper = torch.triu_indices(4, 4, device="cuda")
    nparams = sum(p.numel() for p in params)
    gs = torch.empty(3, 4, nparams, device="cuda", dtype=torch.float64)
    gram = torch.empty(3, REPS, 10, device="cuda", dtype=torch.float64)
    for k in STEPS:
        dest = folder / f"{k}.npz"
        if dest.exists():
            continue
        checkpoint = ROOT / "runs" / f"{method}-s{seed}" / f"model-{k}.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        rng = make_rng(DRAW_SEED, "cuda")
        errors = []
        for draw in range(REPS):
            batch = group_batch(val, ab, rng, offsets)
            for g in range(4):
                start = 256 * g
                for j, piece in enumerate(PIECES):
                    part = tuple(v[start : start + piece] for v in batch)
                    direction = graphs[piece](part)
                    row = gs[j, g]
                    if j:
                        row.copy_(gs[j - 1, g]).mul_(SIZES[j - 1] / SIZES[j]).add_(
                            direction, alpha=piece / SIZES[j]
                        )
                    else:
                        row.copy_(direction)
                    if draw == 0 and g == 0:
                        direct = grad(tuple(v[: SIZES[j]] for v in batch)).double()
                        errors.append(float((row - direct).norm() / direct.norm().clamp_min(1e-16)))
                    start += piece
            values = gs @ gs.transpose(1, 2)
            gram[:, draw] = values[:, upper[0], upper[1]]
        data = gram.cpu().numpy()
        assert (
            max(errors) < 2e-4 and np.isfinite(data).all() and (data[:, :, [0, 4, 7, 9]] > 0).all()
        )
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            gram=data,
            checks=errors,
            reps=REPS,
            sizes=SIZES,
            seed=DRAW_SEED,
            checksum=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        )
        tmp.replace(dest)
        print(method, seed, k, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", type=int)
    run(p.parse_args().task)
