"""Optimizer-specific trends without assuming that FID and conflicts are inversely related."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
METHODS = ("sgd", "rmsprop", "adam", "sam")
NAMES = ("SGD", "RMSprop", "Adam", "SAM")
SEEDS = (17, 29, 43)
COLORS = ("#406a96", "#187b62", "#ad5427", "#8268a6")
QUALITY = 40.0
FID_TOL = 2.0
PAIRS = ("AB", "AC", "AD", "BC", "BD", "CD")


def corr(x, y):
    if len(x) < 4 or len(set(x)) == 1 or len(set(y)) == 1:
        return np.nan
    return float(spearmanr(x, y).statistic)


def stats(d):
    d = d.sort_values("iteration").copy()
    d["delta_fid"] = d.fid.diff()
    d["delta_conflict"] = d.train_any.diff()
    d["previous_fid"] = d.fid.shift()
    return d


def summary(d, full, scope, window):
    if scope == "quality40":
        d = d[d.fid <= QUALITY]
    elif scope == "quality_and_digits":
        d = d[(d.fid <= QUALITY) & (d.class_tv <= 0.1) & (d.confident >= 0.8)]
    ds = full.dropna(subset=["previous_fid"])
    if scope != "all":
        indices = set(d.iteration)
        ds = ds[ds.iteration.isin(indices) & (ds.iteration - window).isin(indices)]
    falls = ds.delta_fid < 0
    return dict(
        n_checkpoints=len(d),
        n_adjacent=len(ds),
        rho_iter_fid=corr(d.iteration, d.fid),
        rho_iter_conflict=corr(d.iteration, d.train_any),
        rho_fid_conflict=corr(d.fid, d.train_any),
        rho_changes=corr(ds.delta_fid, ds.delta_conflict),
        rho_fid_probe256=corr(d.fid, d.probe256_any),
        rho_fid_events=corr(d.fid, d.train_events),
        fid_fell=int(falls.sum()),
        fid_fell_conflict_rose=int((falls & (ds.delta_conflict > 0)).sum()),
        both_ends_good_median_conflicts=ds.train_any.median() if len(ds) else np.nan,
    )


def matched(data):
    # Maximize independent training-run coverage first; break ties in favor of FID 30.
    good = data[data.fid <= QUALITY]
    candidates = []
    for target in np.arange(5, 40.01, 0.25):
        subset = good[abs(good.fid - target) <= FID_TOL].copy()
        if subset.empty:
            continue
        subset["distance"] = abs(subset.fid - target)
        pick = subset.sort_values(["distance", "iteration"]).drop_duplicates(["optimizer", "seed"])
        n = pick.groupby("optimizer").size().reindex(METHODS, fill_value=0)
        candidates.append(((int(n.min()), len(pick), -abs(target - 30)), target, pick))
    if not candidates:
        return None, good
    _, target, pick = max(candidates, key=lambda r: r[0])
    pick = pick.copy()
    pick["target_fid"] = target
    return target, pick


def analysis():
    window = 10000
    out = BASE / "standard_ddpm" / "results" / "ddpm400"
    data = pd.read_csv(out / "checkpoints.csv")
    assert (
        len(data) == 12 * (50000 // window)
        and (data.groupby(["optimizer", "seed"]).size() == 50000 // window).all()
    )
    assert data.iteration.min() == window and data.iteration.max() == 50000
    for col, max_count in [
        ("train_any", window),
        ("train_events", window * 6),
        ("probe256_any", 256),
    ]:
        assert data[col].between(0, max_count).all()
    assert (data.train_any <= data.train_events).all()
    data["quality40"] = data.fid <= QUALITY
    data["quality_digits"] = data.quality40 & (data.class_tv <= 0.1) & (data.confident >= 0.8)
    trend = []
    windows = []
    for m in METHODS:
        sub = data[data.optimizer == m]
        for s in SEEDS:
            d = stats(sub[sub.seed == s])
            for scope in ("all", "quality40", "quality_and_digits"):
                trend.append(
                    dict(optimizer=m, series=str(s), scope=scope, **summary(d, d, scope, window))
                )
            for _, r in d.iterrows():
                windows.append(
                    dict(
                        optimizer=m,
                        seed=s,
                        iteration=int(r.iteration),
                        fid=r.fid,
                        delta_fid=r.delta_fid,
                        conflict=r.train_any,
                        delta_conflict=r.delta_conflict,
                        previous_fid=r.previous_fid,
                        quality40=bool(r.quality40),
                        both_endpoints_quality40=bool(r.quality40 and r.previous_fid <= QUALITY),
                    )
                )
        d = stats(sub.groupby("iteration", as_index=False).mean(numeric_only=True))
        for scope in ("all", "quality40", "quality_and_digits"):
            trend.append(
                dict(optimizer=m, series="mean_3_runs", scope=scope, **summary(d, d, scope, window))
            )
    pd.DataFrame(trend).to_csv(out / "trends.csv", index=False)
    pd.DataFrame(windows).to_csv(out / "windows.csv", index=False)
    target, pick = matched(data)
    pick.to_csv(out / "matched_fid.csv", index=False)
    counts = data.groupby(["optimizer", "iteration"], as_index=False).agg(
        fid=("fid", "mean"),
        fid_sd=("fid", "std"),
        conflicts=("train_any", "sum"),
        pair_events=("train_events", "sum"),
        large_probe=("probe256_any", "sum"),
        medium_probe=("probe64_any", "sum"),
        small_probe=("probe16_any", "sum"),
        qualifying_runs=("quality40", "sum"),
        digit_qualifying_runs=("quality_digits", "sum"),
        confidence=("confident", "mean"),
        class_tv=("class_tv", "mean"),
        border=("border", "mean"),
    )
    counts.to_csv(out / "by_iteration.csv", index=False)
    pairs = []
    for (method, step), group in data.groupby(["optimizer", "iteration"], sort=False):
        for pair in PAIRS:
            pairs.append(
                dict(
                    optimizer=method,
                    iteration=step,
                    timestep_pair=pair,
                    train_conflicts=int(group["train_" + pair].sum()),
                    train_draws=window * len(group),
                    probe16=int(group["probe16_" + pair].sum()),
                    probe64=int(group["probe64_" + pair].sum()),
                    probe256=int(group["probe256_" + pair].sum()),
                    probe_draws=256 * len(group),
                )
            )
    pd.DataFrame(pairs).to_csv(out / "by_timestep_pair.csv", index=False)
    overview = []
    for m in METHODS:
        sub = data[data.optimizer == m]
        late = sub[sub.iteration == 50000]
        good = sub[sub.quality40]
        ws = pd.DataFrame(windows)
        ws = ws[(ws.optimizer == m) & ws.both_endpoints_quality40]
        t = pd.DataFrame(trend)
        t = t[(t.optimizer == m) & (t.series != "mean_3_runs") & (t.scope == "quality40")]
        q = pick[pick.optimizer == m]
        row = dict(
            optimizer=m,
            final_fid=late.fid.mean(),
            final_fid_sd=late.fid.std(),
            best_mean_fid=counts[counts.optimizer == m].fid.min(),
            first_quality_any=int(good.iteration.min()) if len(good) else None,
            runs_reaching40=good.seed.nunique(),
            qualifying_checkpoints=len(good),
            qualifying_digit_checkpoints=int(sub.quality_digits.sum()),
            adjacent_good=len(ws),
            fid_decreased=int((ws.delta_fid < 0).sum()),
            fid_down_conflict_up=int(((ws.delta_fid < 0) & (ws.delta_conflict > 0)).sum()),
            eligible_seed_rhos=int(t.rho_fid_conflict.notna().sum()),
            median_seed_rho=(
                t.rho_fid_conflict.median() if t.rho_fid_conflict.notna().any() else None
            ),
            final_conflicts=int(late.train_any.sum()),
            final_large_conflicts=int(late.probe256_any.sum()),
            final_tv=late.class_tv.mean(),
            final_confident=late.confident.mean(),
            final_border=late.border.mean(),
            matched_target=target,
            matched_runs=len(q),
            matched_mean_fid=q.fid.mean(),
            matched_conflicts_per_window=q.train_any.mean(),
        )
        overview.append(row)
    pd.DataFrame(overview).to_csv(out / "overview.csv", index=False)
    print(pd.DataFrame(overview).round(3).to_string(index=False))
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 7.2), sharex=True, layout="constrained")
    for m, label, color in zip(METHODS, NAMES, COLORS):
        d = counts[counts.optimizer == m].sort_values("iteration")
        x = d.iteration / 1000
        for ax, y in zip(axes, (d.fid, d.conflicts / 3, d.large_probe / 3)):
            ax.plot(x, y, marker="o", ms=3.5, lw=1.7, color=color, label=label)
    axes[0].axhline(40, ls="--", lw=0.9, color=".4")
    axes[0].set_ylabel("FID-5K")
    axes[0].legend(ncols=4, fontsize=8)
    axes[1].set_ylabel(f"Training batches\nwith conflict / {window:,}")
    axes[2].set_ylabel("B=256 per group\nwith conflict / 256")
    axes[2].set_xlabel("Training iterations (thousands)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "fid_and_conflicts.png", dpi=180)
    plt.close(fig)
    with np.load(out / "sample_panels.npz") as p:
        panel_steps = (10000, 20000, 30000, 40000, 50000)
        fig, axes = plt.subplots(
            4, len(panel_steps), figsize=(3.1 * len(panel_steps), 3.5), layout="constrained"
        )
        for i, (m, label) in enumerate(zip(METHODS, NAMES)):
            for j, k in enumerate(panel_steps):
                tiles = p[f"{m}_{k}"]
                grid = np.concatenate(list(tiles[:9]), axis=1)
                axes[i, j].imshow(grid, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                axes[i, j].set(xticks=[], yticks=[])
                for sp in axes[i, j].spines.values():
                    sp.set_visible(False)
                if i == 0:
                    axes[i, j].set_title(f"{k:,} iterations", fontsize=10)
                if j == 0:
                    axes[i, j].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=4)
        fig.savefig(out / "samples.png", dpi=185)
        plt.close(fig)


if __name__ == "__main__":
    analysis()
