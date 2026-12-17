"""Collect raw training and held-out geometry jointly with matched checkpoint quality."""

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE / "standard_ddpm"
WINDOW = 10000
SEEDS = (17, 29, 43)
METHODS = ("sgd", "rmsprop", "adam", "sam")
STEPS = tuple(range(WINDOW, 50001, WINDOW))
PAIRS = ("AB", "AC", "AD", "BC", "BD", "CD")
PAIR_IDX = (1, 2, 3, 5, 6, 8)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def counts(gram):
    signs = gram[:, PAIR_IDX] < 0
    return dict(
        any=int(signs.any(axis=1).sum()),
        events=int(signs.sum()),
        **{p: int(signs[:, i].sum()) for i, p in enumerate(PAIRS)},
    )


def collect(sampler, partial=False, control=False):
    seeds = (17,) if control else SEEDS
    out = ROOT / "results" / sampler
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    files = []
    panels = {}
    for m in METHODS:
        for i, s in enumerate(seeds):
            run = ROOT / "runs" / f"{m}-s{s}"
            measurements = ROOT / sampler / run.name
            raw = run / "actual_gradients.npz"
            if not raw.exists() and partial:
                continue
            with np.load(raw) as payload:
                history = payload["gram"]
            assert history.shape == (50000, 10)
            files.append(raw)
            for k in STEPS:
                probe = ROOT / "probes" / run.name / f"{k}.npz"
                quality = measurements / f"quality-{k}.json"
                if partial and not (probe.exists() and quality.exists()):
                    continue
                q = json.loads(quality.read_text())
                assert q["n_fake"] == 5000 and (q["method"], q["seed"], q["step"]) == (m, s, k)
                with np.load(probe) as d:
                    assert d["checksum"].item() == q["checkpoint_sha256"] and d["reps"] == 256
                    g = d["gram"]
                    assert g.shape == (3, 256, 10)
                files.append(probe)
                loss = json.loads((run / f"val-{k}.json").read_text())["validation_mse"]
                actual = counts(history[k - WINDOW : k])
                row = dict(
                    optimizer=m,
                    seed=s,
                    iteration=k,
                    fid=q["fid"],
                    loss=loss,
                    border=q["border_mean"],
                    class_tv=q["class_tv"],
                    confident=q["confident_fraction"],
                    real_confident=q["real_confident_fraction"],
                    real_classifier_accuracy=q["classifier_test_accuracy"],
                    digit_min=min(q["digit_hist"]),
                    digit_max=max(q["digit_hist"]),
                    classes_present=sum(p > 0 for p in q["digit_hist"]),
                )
                row.update({f"train_{key}": v for key, v in actual.items()})
                for j, n in enumerate((16, 64, 256)):
                    row.update({f"probe{n}_{key}": v for key, v in counts(g[j]).items()})
                for digit, fraction in enumerate(q["digit_hist"]):
                    row[f"digit{digit}"] = fraction
                rows.append(row)
                if not control:
                    with np.load(measurements / f"images-{k}.npz") as d:
                        key = f"{m}_{k}"
                        if key not in panels:
                            panels[key] = np.empty((24, 28, 28), np.uint8)
                        panels[key][i::3] = d["images"][i:24:3]
    if not partial:
        assert len(rows) == len(STEPS) * 4 * len(seeds) and len(files) == (
            len(STEPS) + 1
        ) * 4 * len(seeds)
        with zipfile.ZipFile(out / "gradient_draws.zip", "w", compression=zipfile.ZIP_STORED) as z:
            for f in files:
                z.write(f, f.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(
            out / "generated_images.zip", "w", compression=zipfile.ZIP_STORED
        ) as archive:
            for row in rows:
                name = f'{row["optimizer"]}-s{row["seed"]}'
                step = row["iteration"]
                for filename in (f"images-{step}.npz", f"quality-{step}.json"):
                    archive.write(ROOT / sampler / name / filename, f"{name}/{filename}")
        if panels:
            np.savez_compressed(out / "sample_panels.npz", **panels)
    if rows:
        write_csv(out / ("partial.csv" if partial else "checkpoints.csv"), rows)
    tuned_rates = ROOT / "rates.json"
    shutil.copyfile(tuned_rates if tuned_rates.is_file() else BASE / "rates.json", out / "rates.json")
    print(len(rows), "states", len(files), "files")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sampler", nargs="?", default="ddpm400")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--control", action="store_true")
    a = p.parse_args()
    collect(a.sampler, a.partial, a.control)
