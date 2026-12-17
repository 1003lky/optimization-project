"""Fixed MNIST split, balanced noise groups and shared evaluation draws."""

import gzip
import struct
from pathlib import Path

import numpy as np
import torch


def read_idx(path):
    with gzip.open(path, "rb") as stream:
        magic = struct.unpack(">I", stream.read(4))[0]
        if magic not in (2049, 2051):
            raise ValueError(f"Unexpected IDX header in {path}")
        dims = struct.unpack(">" + "I" * (magic & 255), stream.read(4 * (magic & 255)))
        return torch.from_numpy(np.frombuffer(stream.read(), np.uint8).copy().reshape(dims))


def load_digits(data_dir, device):
    path = Path(data_dir)

    def pair(prefix):
        x = read_idx(path / f"{prefix}-images-idx3-ubyte.gz").unsqueeze(1)
        y = read_idx(path / f"{prefix}-labels-idx1-ubyte.gz").long()
        return x, y

    x, y = pair("train")
    xt, yt = pair("t10k")
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(4027))
    train, val = order[5000:], order[:5000]
    return tuple(a.to(device) for a in (x[train], y[train], x[val], y[val], xt, yt))


def make_rng(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def make_batch(images, ab, n, rng):
    if n % 2:
        raise ValueError("A balanced batch must have an even size")
    device = images.device
    ids = torch.randint(len(images), (n,), generator=rng, device=device)
    mid = len(ab) // 2
    t = torch.cat(
        [
            torch.randint(lo, hi, (n // 2,), generator=rng, device=device)
            for lo, hi in ((0, mid), (mid, len(ab)))
        ]
    )
    x0 = images[ids].float().div_(127.5).sub_(1)
    eps = torch.randn(x0.shape, generator=rng, device=device)
    a = ab[t, None, None, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * eps, t, eps


def epsilon_loss(model, batch):
    xt, t, eps = batch
    return (model(xt, t) - eps).square().flatten(1).mean(1)
