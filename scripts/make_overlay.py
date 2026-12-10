"""Overlay of a predicted structure on the experimental one, superposed on chosen domains.

Usage: python scripts/make_overlay.py data/proteins/O43172 --on D2 D3 --out figures/overlay_O43172.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: E402

from strustagent.config import Config  # noqa: E402
from strustagent.groundtruth import kabsch  # noqa: E402
from strustagent.protein import load_protein  # noqa: E402
from strustagent.render import DOMAIN_COLORS  # noqa: E402


def segments(xyz, idx, color, lw, alpha=1.0):
    s = set(int(i) for i in idx)
    pts, cols = [], []
    for i in range(len(xyz) - 1):
        if i in s and (i + 1) in s and not (np.isnan(xyz[i]).any() or np.isnan(xyz[i + 1]).any()):
            pts.append([xyz[i], xyz[i + 1]])
    return Line3DCollection(pts, colors=color, linewidths=lw, alpha=alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--on", nargs="+", default=["D2", "D3"])
    ap.add_argument("--show", nargs="+", default=None, help="domains to draw (default: all)")
    ap.add_argument("--out", default="figures/overlay.png")
    ap.add_argument("--azim", type=float, default=35)
    ap.add_argument("--elev", type=float, default=20)
    a = ap.parse_args()
    p = load_protein(a.folder, Config())
    pred, expt = p.coords, p.expt_coords
    doms = {d.id: d for d in p.domains}
    show = a.show or list(doms)
    on = np.concatenate([np.asarray(doms[d].residues) for d in a.on])
    ok = on[~np.isnan(pred[on]).any(1) & ~np.isnan(expt[on]).any(1)]
    # superpose the prediction onto the experiment using only the chosen domains
    r, t = kabsch(pred[ok], expt[ok])
    moved = pred @ r.T + t if t.shape == (3,) else (pred @ r) + t
    # sanity: superposition RMSD on the chosen domains should be small
    rmsd = float(np.sqrt(np.mean(np.sum((moved[ok] - expt[ok]) ** 2, axis=1))))
    if rmsd > 5:
        moved = (pred - pred[ok].mean(0)) @ r + expt[ok].mean(0)
        rmsd = float(np.sqrt(np.mean(np.sum((moved[ok] - expt[ok]) ** 2, axis=1))))
    print(f"superposition RMSD on {a.on}: {rmsd:.2f} A")
    for d in show:
        idx = np.asarray(doms[d].residues)
        good = idx[~np.isnan(moved[idx]).any(1) & ~np.isnan(expt[idx]).any(1)]
        print(d, "centroid shift", round(float(np.linalg.norm(moved[good].mean(0) - expt[good].mean(0))), 1), "A")
    allidx = np.concatenate([np.asarray(doms[d].residues) for d in show])
    both = np.vstack([moved[allidx], expt[allidx]])
    both = both[~np.isnan(both).any(1)]
    c = both.mean(0)
    _, _, vt = np.linalg.svd(both - c, full_matrices=False)
    P, E = (moved - c) @ vt.T, (expt - c) @ vt.T
    fig = plt.figure(figsize=(7.5, 5.2))
    ax = fig.add_subplot(111, projection="3d")
    for k, d in enumerate(p.domains):
        if d.id not in show:
            continue
        col = DOMAIN_COLORS[k % len(DOMAIN_COLORS)]
        ecol = "#9A9A9A" if d.id in a.on else "#9CC3E6"
        ax.add_collection3d(segments(E, d.residues, ecol, 3.2, 0.95))
        ax.add_collection3d(segments(P, d.residues, col, 3.2))
    pts = np.vstack([P[allidx], E[allidx]])
    pts = pts[~np.isnan(pts).any(1)]
    lo, hi = pts.min(0), pts.max(0)
    mid, half = (lo + hi) / 2, float((hi - lo).max()) / 2 * 1.02
    ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half); ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.7); ax.set_axis_off(); ax.view_init(elev=a.elev, azim=a.azim)
    hs = [plt.Line2D([0], [0], color=DOMAIN_COLORS[k % len(DOMAIN_COLORS)], lw=3) for k, d in enumerate(p.domains) if d.id in show]
    ls = [f"{d.id}, predicted" for d in p.domains if d.id in show]
    moved_doms = [d for d in show if d not in a.on]
    for d in moved_doms:
        hs.append(plt.Line2D([0], [0], color="#9CC3E6", lw=3)); ls.append(f"{d}, experimental")
    hs.append(plt.Line2D([0], [0], color="#9A9A9A", lw=3)); ls.append(f"{', '.join(a.on)}, experimental")
    ax.legend(hs, ls, loc="lower center", ncol=3, fontsize=9, frameon=False)
    ax.set_title(f"Prediction superposed on the experiment using {' and '.join(a.on)}", fontsize=10)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
