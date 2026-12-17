"""Original MNIST FID reference and Inception feature extraction."""

import hashlib
import os
from pathlib import Path
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np
from scipy import linalg
import torch
from pytorch_fid import inception
from training import PILOT, ROOT, save_json, config
from pilot_data import load_digits

DEST = ROOT / "fid"
FAKE_N = 5000
FEATURE_DIM = FEATURES = 2048
WEIGHTS = PILOT / "fid_weights" / "pt_inception-2015-12-05-6726825d.pth"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_extractor(weights, device):
    if not weights.is_file():
        raise FileNotFoundError(f"Pass --weights pointing to {inception.FID_WEIGHTS_URL}")
    signature = file_hash(weights)
    if not signature.startswith("6726825d"):
        raise ValueError("Weight fingerprint differs from the official FID checkpoint filename")

    def local_weights(url, **kwargs):
        if url != inception.FID_WEIGHTS_URL:
            raise ValueError(f"Unexpected feature model URL: {url}")
        return torch.load(weights, map_location="cpu", weights_only=True)

    # The official model factory uses this one URL loader; only its file transport is replaced.
    with patch.object(inception, "load_state_dict_from_url", local_weights):
        block = inception.InceptionV3.BLOCK_INDEX_BY_DIM[FEATURES]
        net = (
            inception.InceptionV3(
                [block], resize_input=True, normalize_input=True, use_fid_inception=True
            )
            .to(device)
            .eval()
        )
    return net, signature


@torch.no_grad()
def activations(images, extractor):
    assert images.dtype == torch.uint8 and tuple(images.shape[1:]) == (1, 28, 28)
    features = np.empty((len(images), FEATURE_DIM), dtype=np.float32)
    for start in range(0, len(images), 64):
        batch = images[start : start + 64].to(device="cuda", dtype=torch.float32).div_(255)
        features[start : start + len(batch)] = (
            extractor(batch.expand(-1, 3, -1, -1))[0].flatten(1).cpu().numpy()
        )
    assert np.isfinite(features).all()
    return features


def stats(features):
    mean = features.mean(axis=0, dtype=np.float64)
    cov = np.cov(features, rowvar=False)
    return mean, cov


def reference():
    config()
    DEST.mkdir(exist_ok=True, parents=True)
    train = load_digits(PILOT / "data", "cpu")[0]
    assert len(train) == 55000
    net, sig = load_extractor(WEIGHTS, "cuda")
    feats = activations(train, net)
    subset = torch.randperm(len(train), generator=torch.Generator().manual_seed(477808)).numpy()[
        :5000
    ]
    arrays = {"subset": subset}
    for n, f in [(55000, feats), (5000, feats[subset])]:
        mean, cov = stats(f)
        w, vec = linalg.eigh(cov, check_finite=False)
        assert w.min() > -1e-8
        root = (vec * np.sqrt(np.maximum(w, 0))) @ vec.T
        arrays[f"mean{n}"] = mean
        arrays[f"cov{n}"] = cov
        arrays[f"root{n}"] = root
    tmp = DEST / "ref.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.replace(DEST / "reference.npz")
    save_json(
        DEST / "protocol.json",
        dict(
            n_real=55000,
            secondary_real=5000,
            n_fake=5000,
            real_subset_seed=477808,
            real_bytes_sha256=hashlib.sha256(train.numpy().tobytes()).hexdigest(),
            weights_sha256=sig,
            features="pytorch-fid 0.3.0, FID InceptionV3 pool3 2048",
            preprocessing="grayscale repeated to RGB, uint8 / 255, official bilinear resize to 299, normalize [-1,1]",
            sampler="ancestral DDPM, 400 steps, clipped clean estimate",
            noise_seed=7981,
            covariance="sample covariance, float64",
            reference="actual 55000 MNIST training examples, without held-out 5000",
        ),
    )
    print("reference ready", flush=True)


def symmetric_fid(mean, cov, real_mean, real_cov, root):
    inside = root @ cov @ root
    inside = (inside + inside.T) * 0.5
    eig = linalg.eigvalsh(inside, check_finite=False)
    if eig.min() < -1e-7:
        raise ValueError(eig.min())
    value = (
        np.square(mean - real_mean).sum()
        + np.trace(cov)
        + np.trace(real_cov)
        - 2 * np.sqrt(np.maximum(eig, 0)).sum()
    )
    assert np.isfinite(value) and value >= 0
    return float(value)
