"""Does an evidence condition shift how often the agent calls a domain pair reliable, and does it change how well it ranks pairs?

For each condition: the share of pairs called reliable (the truth share is shown for reference) and the AUROC of a signed
confidence score (confidence if reliable, minus confidence if not) for separating well placed from misplaced pairs.
AUROC does not depend on where the agent puts its threshold. Pooled over the chosen modes; intervals resample proteins.
"""

from __future__ import annotations

import numpy as np

from .evaluate import auroc


def collect(proteins, runs_by_mode: dict) -> dict:
    """acc -> list of (truth_reliable, said_reliable, signed_confidence). Unanswered pairs are skipped."""
    out: dict = {}
    for res in runs_by_mode.values():
        for acc, r in res.items():
            p = proteins.get(acc)
            if p is None:
                continue
            for (a, b), t in p.true_pairs.items():
                j = r.pair_judgments.get(f"{a}-{b}")
                if j is None:
                    continue
                s = float(j["confidence"]) * (1.0 if j["reliable"] else -1.0)
                out.setdefault(acc, []).append((not t["wrong"], bool(j["reliable"]), s))
    return out


def _stats(rows_by_acc: dict, picks) -> tuple[float, float]:
    rows = [x for k in picks for x in rows_by_acc.get(k, [])]
    if not rows:
        return float("nan"), float("nan")
    truth = np.array([r[0] for r in rows])
    said = np.array([r[1] for r in rows])
    sc = np.array([r[2] for r in rows])
    return float(said.mean()), auroc(sc[truth], sc[~truth])


def _ci(vals):
    v = np.array([x for x in vals if not np.isnan(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) > 1 else (float("nan"), float("nan"))


def calibration(proteins, runs: dict, ref: str, n_boot: int = 3000, seed: int = 0, print_fn=print) -> dict:
    """runs: condition -> {mode -> {acc -> RunResult}}. Differences are condition minus ref."""
    data = {c: collect(proteins, m) for c, m in runs.items()}
    accs = sorted(set.intersection(*[set(d) for d in data.values()]))
    truth_share = float(np.mean([r[0] for k in accs for r in data[ref].get(k, [])]))
    rng = np.random.default_rng(seed)
    boots = [[accs[i] for i in rng.integers(0, len(accs), len(accs))] for _ in range(n_boot)]
    point = {c: _stats(d, accs) for c, d in data.items()}
    bs = {c: [_stats(d, b) for b in boots] for c, d in data.items()}
    out = {}
    print_fn(f"{len(accs)} proteins; pairs that are truly well placed: {truth_share:.0%}")
    print_fn(f"{'condition':<10}{'says reliable':>16}{'95% interval':>18}{'AUROC':>9}{'95% interval':>18}")
    for c in data:
        sh, au = point[c]
        sl = _ci([x[0] for x in bs[c]])
        al = _ci([x[1] for x in bs[c]])
        print_fn(f"{c:<10}{sh:>16.0%}{f'[{sl[0]:.0%}, {sl[1]:.0%}]':>18}{au:>9.3f}{f'[{al[0]:.3f}, {al[1]:.3f}]':>18}")
        out[c] = {"says_reliable": sh, "auroc": au, "says_reliable_ci": sl, "auroc_ci": al}
    print_fn(f"\nDifference from {ref} (same resampled proteins)")
    for c in data:
        if c == ref:
            continue
        ds = _ci([a[0] - b[0] for a, b in zip(bs[c], bs[ref])])
        da = _ci([a[1] - b[1] for a, b in zip(bs[c], bs[ref])])
        print_fn(f"  {c:<10} says reliable {point[c][0] - point[ref][0]:+.0%} [{ds[0]:+.0%}, {ds[1]:+.0%}]   AUROC {point[c][1] - point[ref][1]:+.3f} [{da[0]:+.3f}, {da[1]:+.3f}]")
        out[f"{c} minus {ref}"] = {"says_reliable": point[c][0] - point[ref][0], "auroc": point[c][1] - point[ref][1], "says_reliable_ci": ds, "auroc_ci": da}
    return out


def _bal(truth: np.ndarray, pred: np.ndarray) -> float:
    """Balanced accuracy for calling a pair reliable (truth True = well placed)."""
    tpr = (pred & truth).sum() / max(truth.sum(), 1)
    tnr = (~pred & ~truth).sum() / max((~truth).sum(), 1)
    return float((tpr + tnr) / 2)


def _best_threshold(sc: np.ndarray, truth: np.ndarray) -> float:
    cands = np.unique(np.r_[-1.01, sc, 1.01])
    return float(max(cands, key=lambda t: _bal(truth, sc > t)))


def crossfit(rows_by_acc: dict) -> dict:
    """Leave one protein out: choose the confidence threshold on the other proteins, apply it to the held-out one.

    Returns acc -> (truth, said_by_agent, said_with_fitted_threshold) arrays.
    """
    out = {}
    for held in rows_by_acc:
        train = [r for k, v in rows_by_acc.items() if k != held for r in v]
        t = _best_threshold(np.array([r[2] for r in train]), np.array([r[0] for r in train]))
        rows = rows_by_acc[held]
        sc = np.array([r[2] for r in rows])
        out[held] = (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), sc > t)
    return out


def recalibrated(proteins, runs: dict, ref: str, n_boot: int = 3000, seed: int = 0, print_fn=print) -> dict:
    """Balanced accuracy at the agent's own decision versus a threshold fitted on other proteins. If the gap between image and text closes, it was a threshold problem."""
    data = {c: collect(proteins, m) for c, m in runs.items()}
    accs = sorted(set.intersection(*[set(d) for d in data.values()]))
    cf = {c: crossfit({k: d[k] for k in accs if k in d}) for c, d in data.items()}
    rng = np.random.default_rng(seed)
    boots = [[accs[i] for i in rng.integers(0, len(accs), len(accs))] for _ in range(n_boot)]

    def pooled(c, picks, which):
        parts = [cf[c][k] for k in picks if k in cf[c]]
        truth = np.concatenate([p[0] for p in parts])
        pred = np.concatenate([p[which] for p in parts])
        return _bal(truth, pred)

    print_fn(f"\nPlacement balanced accuracy at the agent's own decision, and with a threshold fitted on the other proteins (leave one protein out)")
    print_fn(f"{'condition':<10}{'own':>8}{'95% interval':>18}{'refit':>9}{'95% interval':>18}")
    out = {}
    for c in data:
        own, fit = pooled(c, accs, 1), pooled(c, accs, 2)
        lo1, hi1 = _ci([pooled(c, b, 1) for b in boots])
        lo2, hi2 = _ci([pooled(c, b, 2) for b in boots])
        print_fn(f"{c:<10}{own:>8.3f}{f'[{lo1:.3f}, {hi1:.3f}]':>18}{fit:>9.3f}{f'[{lo2:.3f}, {hi2:.3f}]':>18}")
        out[c] = {"own": own, "refit": fit}
    print_fn(f"\nDifference from {ref}")
    for c in data:
        if c == ref:
            continue
        d1 = _ci([pooled(c, b, 1) - pooled(ref, b, 1) for b in boots])
        d2 = _ci([pooled(c, b, 2) - pooled(ref, b, 2) for b in boots])
        print_fn(f"  {c:<10} own {out[c]['own'] - out[ref]['own']:+.3f} [{d1[0]:+.3f}, {d1[1]:+.3f}]   refit {out[c]['refit'] - out[ref]['refit']:+.3f} [{d2[0]:+.3f}, {d2[1]:+.3f}]")
    return out
