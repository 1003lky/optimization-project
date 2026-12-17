"""Audit T=400 conflict counts, FID summaries and local geometry with Python 3.10+.

Usage: python audit_conflicts.py results > audit.json

Inputs: checkpoints.csv and gradient_draws.zip. The latter stores symmetric
4x4 Gram matrices in the order AA, AB, AC, AD, BB, BC, BD, CC, CD, DD.
FID is aggregated from the saved per-checkpoint evaluations, not recomputed
from Inception activations. Neither the GPU nor third-party modules are needed.
"""

import argparse
import ast
import csv
import io
import json
import math
import statistics
import struct
import sys
from pathlib import Path
from zipfile import ZipFile


METHODS = ("sgd", "rmsprop", "adam", "sam")
SEEDS = (17, 29, 43)
TIMES = (10000, 20000, 30000, 40000, 50000)
SIZES = (16, 64, 256)
PAIRS = ("AB", "AC", "AD", "BC", "BD", "CD")
WINDOW = 10000
PROBES = 256


def gram_rows(archive, name, expected_shape):
    """Read the fixed little-endian float64, C-order .npy files in this archive."""
    with ZipFile(io.BytesIO(archive.read(name))) as npz:
        data = npz.read("gram.npy")
    if data[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError(f"{name} needs NumPy .npy format 1.0")
    start = 10 + int.from_bytes(data[8:10], byteorder="little")
    header = ast.literal_eval(data[10:start].decode("latin1"))
    if header != {"descr": "<f8", "fortran_order": False, "shape": expected_shape}:
        raise ValueError(f"Unexpected array layout in {name}: {header}")
    if len(data) - start != math.prod(expected_shape) * 8:
        raise ValueError(f"Unexpected byte count in {name}")
    return struct.iter_unpack("<10d", memoryview(data)[start:])


def summarize_draws(rows, n):
    counts = [0] * len(PAIRS)
    any_count = 0
    negative_cosine_sum = 0.0
    row_sum_negative = 0
    for _ in range(n):
        aa, ab, ac, ad, bb, bc, bd, cc, cd, dd = next(rows)
        if not all(map(math.isfinite, (aa, ab, ac, ad, bb, bc, bd, cc, cd, dd))):
            raise ValueError("Invalid Gram matrix value")
        if min(aa, bb, cc, dd) <= 0:
            raise ValueError("Undefined cosine for a zero-norm gradient")
        if min(ab, ac, ad, bc, bd, cd) >= 0:
            continue
        any_count += 1
        dots = (ab, ac, ad, bc, bd, cd)
        norm_products_squared = (aa * bb, aa * cc, aa * dd, bb * cc, bb * dd, cc * dd)
        for i, dot in enumerate(dots):
            if dot < 0:
                counts[i] += 1
                negative_cosine_sum += -dot / math.sqrt(norm_products_squared[i])
        # For d = -(g_A+g_B+g_C+g_D)/4, g_i'd = -sum_j G_ij / 4.
        # This tests that reference direction only, not a finite loss change.
        sums = (aa + ab + ac + ad, ab + bb + bc + bd, ac + bc + cc + cd, ad + bd + cd + dd)
        row_sum_negative += min(sums) < 0
    return {
        "draws": n,
        "any": any_count,
        "pairs": counts,
        "negative_cosine_sum": negative_cosine_sum,
        "negative_row_sum": row_sum_negative,
    }


def pool(records):
    n = sum(row["draws"] for row in records)
    any_count = sum(row["any"] for row in records)
    pairs = [sum(values) for values in zip(*(row["pairs"] for row in records))]
    events = sum(pairs)
    harm = sum(row["negative_row_sum"] for row in records)
    magnitude = sum(row["negative_cosine_sum"] for row in records)
    return {
        "draws": n,
        "any": any_count,
        "any_pct": 100 * any_count / n,
        "pair_counts": pairs,
        "pair_events": events,
        "pair_pct": 100 * events / (len(PAIRS) * n),
        "mean_abs_negative_cosine": magnitude / events if events else None,
        "negative_row_sum": harm,
        "negative_row_sum_pct": 100 * harm / n,
        "negative_row_sum_given_any_pct": 100 * harm / any_count if any_count else None,
    }


def verify_counts(raw, csv_row, group, key):
    observed = [raw["any"], sum(raw["pairs"]), *raw["pairs"]]
    expected = [int(csv_row[f"{group}_{field}"]) for field in ("any", "events", *PAIRS)]
    if observed != expected:
        raise ValueError(f"Count mismatch at {key}, {group}: {observed} versus {expected}")


def read_runs(directory):
    with (directory / "checkpoints.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["optimizer"], int(r["seed"]), int(r["iteration"])): r for r in rows}
    expected = {(m, s, t) for m in METHODS for s in SEEDS for t in TIMES}
    if len(index) != len(rows) or index.keys() != expected:
        raise ValueError("Expected one row per optimizer, seed and checkpoint")
    records = {}
    with ZipFile(directory / "gradient_draws.zip") as archive:
        for method in METHODS:
            for seed in SEEDS:
                run = f"{method}-s{seed}"
                train = gram_rows(archive, f"runs/{run}/actual_gradients.npz", (TIMES[-1], 10))
                for t in TIMES:
                    key = (method, seed, t)
                    saved = index[key]
                    training = summarize_draws(train, WINDOW)
                    verify_counts(training, saved, "train", key)
                    draws = gram_rows(archive, f"probes/{run}/{t}.npz", (len(SIZES), PROBES, 10))
                    probes = {}
                    for size in SIZES:
                        probes[size] = summarize_draws(draws, PROBES)
                        verify_counts(probes[size], saved, f"probe{size}", key)
                    records[key] = {
                        "train": training,
                        "probes": probes,
                        "fid": float(saved["fid"]),
                        "loss": float(saved["loss"]),
                    }
    return records


def summarize_method(records, method):
    windows = []
    for t in TIMES:
        runs = [records[method, seed, t] for seed in SEEDS]
        fid = [r["fid"] for r in runs]
        train = [r["train"] for r in runs]
        pooled = pool(train)
        windows.append({
            "step": t,
            "fid_mean": statistics.mean(fid),
            "fid_sample_sd": statistics.stdev(fid),
            "fid_by_seed": fid,
            "loss_mean": statistics.mean(r["loss"] for r in runs),
            "training": pooled,
            "any_by_seed": [row["any"] for row in train],
            "pair_events_by_seed": [sum(row["pairs"]) for row in train],
            "negative_row_sum_by_seed": [row["negative_row_sum"] for row in train],
            "mean_abs_negative_cosine_by_seed": [pool([row])["mean_abs_negative_cosine"] for row in train],
            "probe_any_by_size_and_seed": {
                size: [r["probes"][size]["any"] for r in runs] for size in SIZES
            },
        })
    first, last = windows[0], windows[-1]
    change = {}
    for field, scale, name in [
        ("any_by_seed", 100 / WINDOW, "any_pp"),
        ("pair_events_by_seed", 100 / (6 * WINDOW), "pair_pp"),
        ("fid_by_seed", 1, "fid"),
    ]:
        shifts = [(b - a) * scale for a, b in zip(first[field], last[field])]
        change[name] = {"by_seed": shifts, "mean": statistics.mean(shifts)}
    fid_down_any_up = 0
    fid_down_pair_up = 0
    fid_down = 0
    for seed in SEEDS:
        trajectory = [records[method, seed, t] for t in TIMES]
        for previous, current in zip(trajectory, trajectory[1:]):
            if current["fid"] < previous["fid"]:
                fid_down += 1
                a, b = previous["train"], current["train"]
                fid_down_any_up += b["any"] > a["any"]
                fid_down_pair_up += sum(b["pairs"]) > sum(a["pairs"])
    return {
        "negative_row_sum_interpretation": (
            "same-batch first-order SGD direction" if method == "sgd"
            else "hypothetical equal-weight SGD direction, not the optimizer's actual update"
        ),
        "windows": windows,
        "last_minus_first": change,
        "adjacent_fid_decreases": fid_down,
        "of_these_any_increases": fid_down_any_up,
        "of_these_pair_increases": fid_down_pair_up,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing checkpoints.csv and gradient_draws.zip")
    args = parser.parse_args()
    records = read_runs(args.results)
    output = {
        "seeds": SEEDS,
        "pairs": PAIRS,
        "updates_per_run_window": WINDOW,
        "probe_draws_per_seed_and_size": PROBES,
        "methods": {method: summarize_method(records, method) for method in METHODS},
    }
    paired = {}
    for field in ("fid", "any_pct", "pair_pct"):
        diffs = []
        for seed in SEEDS:
            a, b = (records[m, seed, TIMES[-1]] for m in ("adam", "rmsprop"))
            if field == "fid":
                diffs.append(a["fid"] - b["fid"])
            else:
                diffs.append(pool([a["train"]])[field] - pool([b["train"]])[field])
        paired[field] = {"by_seed": diffs, "mean": statistics.mean(diffs), "sample_sd": statistics.stdev(diffs)}
    output["final_adam_minus_rmsprop"] = paired
    json.dump(output, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == "__main__":
    main()
