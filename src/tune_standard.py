"""Choose one learning rate per optimizer on a separate pilot, blind to conflict and FID."""

import argparse
import json
import math
from train400 import ROOT, METHODS, SerialMNIST, PILOT, config, native_opt, schedule, group_batch
from training import graph_function, make_rng, save_json
from training import assign_gradient, evaluate
from pilot_data import epsilon_loss, load_digits
import torch
from torch.nn.utils import parameters_to_vector

RATES = {
    "sgd": (0.01, 0.03, 0.08),
    "rmsprop": (0.0001, 0.0003, 0.001),
    "adam": (0.0001, 0.0003, 0.001),
    "sam": (0.01, 0.03, 0.08),
}


def tune(task):
    config()
    method = METHODS[task // 3]
    rate = RATES[method][task % 3]
    torch.manual_seed(79)
    m = SerialMNIST().cuda()
    ps = list(m.parameters())
    opt = native_opt(method, ps, rate)
    train, _, val, _, _, _ = load_digits(PILOT / "data", "cuda")
    ab = schedule("cuda")
    rng = make_rng(12079, "cuda")
    offsets = torch.arange(4, device="cuda").repeat_interleave(16) * 100

    def grad(data):
        return parameters_to_vector(torch.autograd.grad(epsilon_loss(m, data).mean(), ps)).detach()

    def update(data):
        g = grad(data)
        if method == "sam":
            with torch.no_grad():
                saved = [p.clone() for p in ps]
                perturb = g * (0.05 / g.norm().clamp_min(1e-12))
                torch._foreach_add_(
                    ps, [v.view_as(p) for v, p in zip(perturb.split([p.numel() for p in ps]), ps)]
                )
            g = grad(data)
            with torch.no_grad():
                torch._foreach_copy_(ps, saved)
        return g

    warm = group_batch(train, ab, make_rng(980, "cuda"), offsets)
    re = graph_function(update, warm)
    assign_gradient(m, re(warm))
    scores = []
    for k in range(1, 701):
        re(group_batch(train, ab, rng, offsets))
        opt.step()
        if k in (300, 500, 700):
            score = evaluate(m, val, ab, 41907, 2048)["overall"]
            if not math.isfinite(score):
                break
            scores.append(score)
    path = ROOT / "tuning" / f"{task}.json"
    save_json(
        path,
        dict(
            method=method, lr=rate, loss=scores, score=sum(scores) / 3 if len(scores) == 3 else None
        ),
    )
    print(method, rate, scores, flush=True)


def select():
    rows = [json.loads((ROOT / "tuning" / f"{i}.json").read_text()) for i in range(12)]
    rates = {
        m: min(
            (r for r in rows if r["method"] == m and r["score"] is not None),
            key=lambda r: r["score"],
        )["lr"]
        for m in METHODS
    }
    save_json(ROOT / "rates.json", rates)
    print(rates)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action")
    p.add_argument("task", type=int, nargs="?")
    a = p.parse_args()
    if a.action == "rates":
        select()
    else:
        tune(a.task)
