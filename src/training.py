"""Shared CUDA-graph, validation and persistence helpers for the T=400 experiment."""

import json
import os
from pathlib import Path
import torch
from pilot_data import epsilon_loss, make_batch, make_rng

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
PILOT = Path(__file__).resolve().parent.parent
ROOT = PILOT / "src" / "standard_ddpm"


def config():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def atomic_weight(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def graph_function(fn, inputs):
    # Models have no dropout or batch statistics. Warm-up computes gradients
    # only, never an optimizer update. Replays always read current weights.
    static = tuple(v.clone() for v in inputs)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn(static)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(static)

    def replay(data):
        for dest, src in zip(static, data):
            dest.copy_(src)
        graph.replay()
        return output

    return replay


def assign_gradient(model, flat):
    start = 0
    for p in model.parameters():
        stop = start + p.numel()
        p.grad = flat[start:stop].view_as(p)
        start = stop


def save_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, images, ab, seed, n):
    rng = make_rng(seed, images.device)
    scores = []
    model.eval()
    for start in range(0, n, 128):
        batch = make_batch(images, ab, min(128, n - start), rng)
        scores.append(torch.stack(epsilon_loss(model, batch).chunk(2)).sum(1))
    low, high = (torch.stack(scores).sum(0) * (2 / n)).tolist()
    model.train()
    return dict(low=low, high=high, overall=(low + high) / 2)
