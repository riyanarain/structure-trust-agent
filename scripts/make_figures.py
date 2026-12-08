"""Figures for the report, read from the finished run folders. No model calls.

Usage (from the repo root, venv active):
    python scripts/make_figures.py --config config_fs.json --runs runs/big --lite runs/big_lite --probe runs/big_probe --out figures

Writes fig_main.png, fig_calibration.png, fig_designs.png and fig_probe.png.
Intervals are 95% bootstrap intervals that resample proteins.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from strustagent.calibration import _bal, _ci, collect, crossfit  # noqa: E402
from strustagent.cli import load_all, load_results  # noqa: E402
from strustagent.config import Config  # noqa: E402
from strustagent.evaluate import evaluate_method, pair_metrics  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
COL = {"base": "#8a8a8a", "seq": "#b9a36b", "image": "#c0504d", "text": "#2f6f9f", "both": "#5a8f5a", "design": "#d98c8a"}
N_BOOT = 2000


def boot_mean(vals: np.ndarray, rng) -> tuple[float, float, float]:
    v = vals[~np.isnan(vals)]
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_pair_bal(rows_by_acc: dict, rng) -> tuple[float, float, float]:
    accs = [k for k, v in rows_by_acc.items() if v]
    point = pair_metrics([r for k in accs for r in rows_by_acc[k]])["balanced_accuracy"]
    vals = []
    for _ in range(N_BOOT):
        picks = [accs[i] for i in rng.integers(0, len(accs), len(accs))]
        vals.append(pair_metrics([r for k in picks for r in rows_by_acc[k]])["balanced_accuracy"])
    vals = np.array([x for x in vals if not np.isnan(x)])
    return float(point), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_all(proteins, runs: Path, methods: dict, cfg) -> dict:
    out = {}
    for label, method in methods.items():
        d = runs / method.replace(":", "_")
        if not d.is_dir():
            print(f"skip {label}: {d} not found")
            continue
        res = {k: v for k, v in load_results(runs, method).items() if k in proteins}
        out[label] = evaluate_method(proteins, res, cfg)
    return out


def bar_panel(ax, labels, stats, colors, title, xlabel, ref=None):
    ys = np.arange(len(labels))[::-1]
    for y, s, c in zip(ys, stats, colors):
        ax.barh(y, s[0], color=c, height=0.62)
        ax.plot([s[1], s[2]], [y, y], color="black", lw=1)
        ax.text(max(s[2], s[0]) + 0.01, y, f"{s[0]:.2f}", va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9)
    if ref is not None:
        ax.axvline(ref, color="black", lw=0.6, ls=":")


def fig_main(proteins, runs: Path, out: Path, cfg, tag: str, suffix: str):
    rng = np.random.default_rng(0)
    methods = {
        "pLDDT threshold": "plddt_threshold",
        "PAE threshold": "pae_threshold",
        "Sequence only": "notools:seq",
        "Image": "notools:image",
        "Text": "notools:text",
        "Image + text": "notools:both",
    }
    ev = evaluate_all(proteins, runs, methods, cfg)
    labels = [k for k in methods if k in ev]
    colors = [COL["base"], COL["base"], COL["seq"], COL["image"], COL["text"], COL["both"]][: len(labels)]
    colors = [c for k, c in zip(methods, [COL["base"], COL["base"], COL["seq"], COL["image"], COL["text"], COL["both"]]) if k in ev]
    sp = [boot_mean(np.array([m["spearman"] for m in ev[k]["per_protein"].values()]), rng) for k in labels]
    pb = [boot_pair_bal(ev[k]["pair_rows"], rng) for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    bar_panel(axes[0], labels, sp, colors, "Per-residue trust", "Spearman with true lDDT")
    bar_panel(axes[1], labels, pb, colors, "Domain placement", "Balanced accuracy", ref=0.5)
    axes[1].set_xlim(0.4, 0.9)
    fig.suptitle(tag, fontsize=9, y=1.02)
    fig.tight_layout()
    fig.savefig(out / f"fig_main{suffix}.png", bbox_inches="tight")
    plt.close(fig)


def fig_designs(proteins, runs: Path, out: Path, cfg):
    rng = np.random.default_rng(1)
    methods = {
        "Sequence only": "notools:seq",
        "Image (standard)": "notools:image",
        "+ pLDDT chart": "notools:imgprof",
        "+ expected-error view": "notools:imgpae",
        "+ contact map": "notools:imgcontact",
        "Structure only": "notools:struct",
        "PAE matrix only": "notools:matrix",
        "Text": "notools:text",
    }
    ev = evaluate_all(proteins, runs, methods, cfg)
    labels = [k for k in methods if k in ev]
    cols = {"Sequence only": COL["seq"], "Image (standard)": COL["image"], "Text": COL["text"]}
    colors = [cols.get(k, COL["design"]) for k in labels]
    sp = [boot_mean(np.array([m["spearman"] for m in ev[k]["per_protein"].values()]), rng) for k in labels]
    pb = [boot_pair_bal(ev[k]["pair_rows"], rng) for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    bar_panel(axes[0], labels, sp, colors, "Per-residue trust", "Spearman with true lDDT")
    bar_panel(axes[1], labels, pb, colors, "Domain placement", "Balanced accuracy", ref=0.5)
    axes[1].set_xlim(0.4, 0.9)
    fig.tight_layout()
    fig.savefig(out / "fig_designs.png", bbox_inches="tight")
    plt.close(fig)


def fig_calibration(proteins, runs: Path, out: Path, cfg, lite: Path | None):
    conds = [("Image", "image"), ("Text", "text"), ("Image + text", "both")]
    colors = [COL["image"], COL["text"], COL["both"]]
    sources = [("Gemini 3.8 Flash", runs)] + ([("Gemini 3.5 Flash-Lite", lite)] if lite and lite.is_dir() else [])
    fig, axes = plt.subplots(len(sources), 2, figsize=(7.2, 2.5 * len(sources)), squeeze=False)
    rng = np.random.default_rng(2)
    for row, (name, rdir) in enumerate(sources):
        data = {}
        for label, c in conds:
            res = {k: v for k, v in load_results(rdir, f"notools:{c}").items() if k in proteins}
            data[label] = collect(proteins, {"notools": res})
        accs = sorted(set.intersection(*[set(d) for d in data.values()]))
        truth_share = float(np.mean([r[0] for k in accs for r in data["Text"][k]]))
        boots = [[accs[i] for i in rng.integers(0, len(accs), len(accs))] for _ in range(N_BOOT // 2)]
        ax = axes[row][0]
        for i, ((label, _), col) in enumerate(zip(conds, colors)):
            def share(picks):
                rows = [r for k in picks for r in data[label][k]]
                return float(np.mean([r[1] for r in rows]))

            m = share(accs)
            lo, hi = _ci([share(b) for b in boots])
            ax.bar(i, m, color=col, width=0.6)
            ax.plot([i, i], [lo, hi], color="black", lw=1)
            ax.text(i, hi + 0.02, f"{m:.0%}", ha="center", fontsize=8)
        ax.axhline(truth_share, color="black", ls="--", lw=0.8)
        ax.text(-0.45, truth_share + 0.02, f"true share {truth_share:.0%}", ha="left", fontsize=7)
        ax.set_xticks(range(3))
        ax.set_xticklabels([c[0] for c in conds])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(f"{name}\nShare called reliable")
        if row == 0:
            ax.set_title("Pairs called reliable", fontsize=9)
        cf = {label: crossfit({k: data[label][k] for k in accs}) for label, _ in conds}

        def pooled(label, picks, which):
            parts = [cf[label][k] for k in picks]
            return _bal(np.concatenate([p[0] for p in parts]), np.concatenate([p[which] for p in parts]))

        ax = axes[row][1]
        w = 0.36
        for i, ((label, _), col) in enumerate(zip(conds, colors)):
            for j, (which, hatch) in enumerate([(1, None), (2, "//")]):
                m = pooled(label, accs, which)
                lo, hi = _ci([pooled(label, b, which) for b in boots])
                x = i + (j - 0.5) * w
                ax.bar(x, m, width=w, color=col, hatch=hatch, edgecolor="white" if hatch else col)
                ax.plot([x, x], [lo, hi], color="black", lw=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels([c[0] for c in conds])
        ax.set_ylim(0.4, 0.9)
        ax.axhline(0.5, color="black", lw=0.6, ls=":")
        ax.set_ylabel("Balanced accuracy")
        if row == 0:
            ax.set_title("Own decision (solid), refit threshold (hatched)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig_probe(probe: Path, out: Path):
    tasks = [("pae_pair", "PAE matrix: mean PAE per domain pair (Å)"), ("plddt_frac", "Structure render: % residues pLDDT < 70"), ("plddt_domain", "pLDDT chart: mean pLDDT per domain")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (task, title) in zip(axes, tasks):
        t, e = [], []
        for f in sorted((probe / task).glob("*.json")):
            rec = json.loads(f.read_text())
            if rec["error"]:
                continue
            for it in rec["items"]:
                if it["estimate"] is not None:
                    t.append(it["truth"])
                    e.append(it["estimate"])
        t, e = np.array(t), np.array(e)
        if len(t) == 0:
            ax.set_title(f"{task}: no data", fontsize=8)
            continue
        ax.scatter(t, e, s=5, alpha=0.4, color=COL["text"], linewidths=0)
        lim = [min(t.min(), e.min()), max(t.max(), e.max())]
        ax.plot(lim, lim, color="black", lw=0.7)
        ax.set_xlabel("True value")
        ax.set_ylabel("Model estimate")
        ax.set_title(title, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "fig_probe.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="data/proteins")
    ap.add_argument("--runs", default="runs/big")
    ap.add_argument("--lite", default="runs/big_lite")
    ap.add_argument("--probe", default="runs/big_probe")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    cfg = Config.load(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proteins = load_all(Path(a.data_dir), cfg, require_pairs=True)
    # the same proteins as the runs (those with at least one scoreable domain pair)
    runs = Path(a.runs)
    fig_main(proteins, runs, out, cfg, "Gemini 3.8 Flash, no tools", "")
    if Path(a.lite).is_dir():
        fig_main(proteins, Path(a.lite), out, cfg, "Gemini 3.5 Flash-Lite, no tools", "_lite")
    fig_designs(proteins, runs, out, cfg)
    fig_calibration(proteins, runs, out, cfg, Path(a.lite))
    if Path(a.probe).is_dir():
        fig_probe(Path(a.probe), out)
    print(f"wrote figures to {out}/")


if __name__ == "__main__":
    main()