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
