"""T=400 MNIST training and pre-update gradient geometry on every real minibatch."""

import argparse
import json
from itertools import product
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from training import (
    PILOT,
    ROOT,
    config,
    graph_function,
    make_rng,
    save_json,
    atomic_weight,
)
from training import assign_gradient, evaluate
from pilot_data import epsilon_loss, load_digits
from std_model import build_standard as SerialMNIST

METHODS = ("sgd", "rmsprop", "adam", "sam")
SEEDS = (17, 29, 43)
RUNS = [(m, s) for s, m in product(SEEDS, ("adam", "rmsprop", "sgd", "sam"))]
WINDOW = 10000
STEPS = tuple(range(WINDOW, 50001, WINDOW))
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def schedule(device):
    return (
        (1 - torch.linspace(0.0001, 0.02, 400, dtype=torch.float64, device=device))
        .cumprod(0)
        .float()
    )


def group_batch(images, ab, rng, offsets):
    n = offsets.numel()
    index = torch.randint(len(images), (n,), generator=rng, device=ab.device)
    t = torch.randint(100, (n,), generator=rng, device=ab.device) + offsets
    clean = images[index].float().div_(127.5).sub_(1.0)
    noise = torch.randn(clean.shape, generator=rng, device=ab.device)
    a = ab[t, None, None, None]
    return a.sqrt() * clean + (1 - a).sqrt() * noise, t, noise


def native_opt(method, params, lr):
    if method == "adam":
        return torch.optim.Adam(params, lr=lr, fused=True)
    if method == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.99, momentum=0, eps=1e-8, foreach=True)
    return torch.optim.SGD(params, lr=lr, momentum=0, foreach=True)


def train(task, until=50000):
    config()
    method, seed = RUNS[task]
    folder = ROOT / "runs" / f"{method}-s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        return
    rates_file = (
        ROOT / "rates.json" if (ROOT / "rates.json").exists() else PILOT / "src" / "rates.json"
    )
    lr = json.loads(rates_file.read_text())[method]
    torch.manual_seed(seed)
    model = SerialMNIST(n_steps=400).cuda()
    params = list(model.parameters())
    opt = native_opt(method, params, lr)
    train_x, _, val, _, _, _ = load_digits(PILOT / "data", "cuda")
    ab = schedule("cuda")
    offsets = torch.arange(4, device="cuda").repeat_interleave(16) * 100
    upper = torch.triu_indices(4, 4, device="cuda")

    def gradients(data):
        g = []
        for i in range(4):
            chunk = tuple(x[i * 16 : (i + 1) * 16] for x in data)
            g.append(
                parameters_to_vector(
                    torch.autograd.grad(epsilon_loss(model, chunk).mean(), params)
                ).detach()
            )
        return torch.stack(g)

    def direction(data):
        gs = gradients(data)
        gd = gs.double()
        mat = gd @ gd.T
        avg = gs.mean(dim=0)
        if method == "sam":
            with torch.no_grad():
                orig = [p.clone() for p in params]
                offset = avg * (0.05 / avg.norm().clamp_min(1e-12))
                torch._foreach_add_(
                    params,
                    [
                        v.view_as(p)
                        for v, p in zip(offset.split([p.numel() for p in params]), params)
                    ],
                )
            avg = gradients(data).mean(dim=0)
            with torch.no_grad():
                torch._foreach_copy_(params, orig)
        return avg, mat[upper[0], upper[1]]

    warm = group_batch(train_x, ab, make_rng(980, "cuda"), offsets)
    replay = graph_function(direction, warm)
    test = replay(warm)
    ref = direction(warm)
    for a, b in zip(test, ref):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=1e-7)
    # Check the stratified four-group mean against the full 64-example objective.
    g = gradients(warm).mean(dim=0)
    full = parameters_to_vector(
        torch.autograd.grad(epsilon_loss(model, warm).mean(), params)
    ).detach()
    assert ((g - full).norm() / full.norm()).item() < 1e-4
    assign_gradient(model, test[0])
    hist = torch.empty((50000, 10), device="cuda", dtype=torch.float64)
    rng = make_rng(12000 + seed, "cuda")
    current = 0
    latest = folder / "latest.pt"
    if latest.exists():
        v = torch.load(latest, map_location="cpu", weights_only=False)
        assert (v["method"], v["seed"], v["lr"]) == (method, seed, lr)
        current = v["step"]
        model.load_state_dict(v["model"])
        opt.load_state_dict(v["optimizer"])
        rng.set_state(v["rng"])
        hist[:current].copy_(v["history"])
    for step in range(current + 1, until + 1):
        _, geometry = replay(group_batch(train_x, ab, rng, offsets))
        hist[step - 1].copy_(geometry)
        opt.step()
        if step % 2500:
            continue
        if step in STEPS:
            mse = evaluate(model, val, ab, 3097, 4096)["overall"]
            assert np.isfinite(mse)
            atomic_weight(model.state_dict(), folder / f"model-{step}.pt")
            save_json(folder / f"val-{step}.json", dict(step=step, validation_mse=mse))
        state = dict(
            method=method,
            seed=seed,
            lr=lr,
            step=step,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=rng.get_state(),
            history=hist[:step].cpu(),
        )
        atomic_weight(state, latest)
        print(method, seed, step, flush=True)
    if until < 50000:
        return
    log = hist.cpu().numpy()
    assert np.isfinite(log).all() and (log[:, [0, 4, 7, 9]] > 0).all()
    np.savez_compressed(folder / "actual_gradients.npz", gram=log)
    save_json(
        folder / "done.json",
        dict(
            method=method,
            seed=seed,
            steps=50000,
            lr=lr,
            n_params=sum(p.numel() for p in params),
            variant="ddpm",
            batch=64,
            per_group=16,
            schedule="linear 1e-4 to .02",
            alpha_end=float(ab[-1]),
            ema=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", type=int)
    p.add_argument("--until", type=int, choices=STEPS, default=50000)
    a = p.parse_args()
    train(a.task, a.until)
