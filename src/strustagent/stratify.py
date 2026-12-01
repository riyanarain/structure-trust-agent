"""Where does one evidence condition beat another? Exploratory stratified analysis.

Per-protein and per-pair differences (condition A minus condition B) are averaged over the chosen modes
(notools, fixed, agent), then grouped by properties of the prediction (length, confidence, number of domains,
between-domain PAE) and by pLDDT band. Intervals are bootstrap over proteins. With about 40 proteins and many strata
these are hypotheses, not tests.
"""

from __future__ import annotations

import numpy as np

from .evaluate import paired_bootstrap, residue_metrics


def _pair_pae(p, a: str, b: str) -> float:
    ra, rb = p.domain(a).residues, p.domain(b).residues
    return float((p.pae[np.ix_(ra, rb)].mean() + p.pae[np.ix_(rb, ra)].mean()) / 2)


def protein_features(p) -> dict:
    return {
        "length": float(p.length),
        "mean_plddt": float(p.plddt.mean()),
        "frac_plddt_below_70": float((p.plddt < 70).mean()),
        "n_domains": float(len(p.domains)),
        "mean_pae": float(p.pae.mean()),
        "n_scored_pairs": float(len(p.true_pairs)),
        "n_misplaced_pairs": float(sum(v["wrong"] for v in p.true_pairs.values())),
    }


def _tertiles(values: dict) -> dict:
    """acc -> label for the low, middle and high third of a continuous feature."""
    v = np.array(list(values.values()))
    lo, hi = np.quantile(v, [1 / 3, 2 / 3])
    out = {}
    for k, x in values.items():
        out[k] = f"low (<={lo:.3g})" if x <= lo else f"high (>{hi:.3g})" if x > hi else f"mid ({lo:.3g} to {hi:.3g})"
    return out


def _cluster_boot(units: dict, n_boot: int = 5000, seed: int = 0) -> dict:
    """units: protein -> list of per-pair differences. Mean over pairs, resampling proteins."""
    keys = [k for k, v in units.items() if v]
    if len(keys) < 2:
        return {"n": len(keys), "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        vals = [x for i in pick for x in units[keys[i]]]
        means.append(np.mean(vals))
    allv = [x for k in keys for x in units[k]]
    return {"n": len(keys), "mean": float(np.mean(allv)), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5))}


def per_protein_scores(proteins, runs_by_mode: dict, cfg) -> tuple[dict, dict]:
    """runs_by_mode: mode -> {acc: RunResult}. Returns spearman[acc] (mean over modes) and pair_correct[acc][pair] (mean over modes)."""
    spear, correct = {}, {}
    for acc, p in proteins.items():
        sp, cs = [], {}
        for res in runs_by_mode.values():
            r = res.get(acc)
            if r is None:
                continue
            sp.append(residue_metrics(p, r, cfg)["spearman"])
            for (a, b), truth in p.true_pairs.items():
                j = r.pair_judgments.get(f"{a}-{b}")
                ok = j is not None and ((not j["reliable"]) == truth["wrong"])  # an unanswered pair counts as wrong
                cs.setdefault(f"{a}-{b}", []).append(float(ok))
        spear[acc] = float(np.nanmean(sp)) if sp and np.any(~np.isnan(sp)) else float("nan")
        correct[acc] = {k: float(np.mean(v)) for k, v in cs.items()}
    return spear, correct


def stratify(proteins, runs_a: dict, runs_b: dict, cfg, label_a: str, label_b: str, print_fn=print) -> dict:
    sa, ca = per_protein_scores(proteins, runs_a, cfg)
    sb, cb = per_protein_scores(proteins, runs_b, cfg)
    accs = [k for k in proteins if not np.isnan(sa[k]) and not np.isnan(sb[k])]
    feats = {k: protein_features(proteins[k]) for k in accs}
    report = {}

    def line(name, d):
        return f"  {name:<34}n={d['n']:<3} {label_a}-{label_b}: {d['mean_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"

    print_fn(f"\nResidue ranking (Spearman with true lDDT), {label_a} minus {label_b}, averaged over modes")
    d = paired_bootstrap(np.array([sa[k] for k in accs]), np.array([sb[k] for k in accs]))
    print_fn(line("all proteins", d))
    report["all"] = d
    for feat in ("length", "mean_plddt", "frac_plddt_below_70", "mean_pae"):
        labels = _tertiles({k: feats[k][feat] for k in accs})
        print_fn(f" by {feat}")
        for lab in sorted(set(labels.values())):
            ks = [k for k in accs if labels[k] == lab]
            d = paired_bootstrap(np.array([sa[k] for k in ks]), np.array([sb[k] for k in ks]))
            print_fn(line(lab, d))
            report[f"{feat}:{lab}"] = d
    print_fn(" by number of domains")
    for lab, ks in (("2 domains", [k for k in accs if feats[k]["n_domains"] == 2]), ("3 or more domains", [k for k in accs if feats[k]["n_domains"] >= 3])):
        if len(ks) >= 2:
            d = paired_bootstrap(np.array([sa[k] for k in ks]), np.array([sb[k] for k in ks]))
            print_fn(line(lab, d))
            report[f"domains:{lab}"] = d

    # pLDDT bands: Spearman between trust and true lDDT inside the band, per protein, then averaged over modes
    print_fn(f"\nResidue ranking inside pLDDT bands (Spearman within band, proteins with at least 15 residues in the band)")
    bands = [(0, 50), (50, 70), (70, 90), (90, 101)]
    from scipy import stats as st

    def band_scores(runs_by_mode, lo, hi):
        out = {}
        for acc in accs:
            p = proteins[acc]
            m = (p.plddt >= lo) & (p.plddt < hi) & ~np.isnan(p.true_lddt)
            if m.sum() < 15:
                continue
            vals = []
            for res in runs_by_mode.values():
                r = res.get(acc)
                if r is None or r.residue_trust is None:
                    continue
                t = np.array([cfg.unscored_residue_default if (x is None or x != x) else x for x in r.residue_trust], float)
                if np.ptp(t[m]) == 0:
                    continue
                vals.append(st.spearmanr(t[m], p.true_lddt[m])[0])
            if vals:
                out[acc] = float(np.mean(vals))
        return out

    for lo, hi in bands:
        ba, bb = band_scores(runs_a, lo, hi), band_scores(runs_b, lo, hi)
        ks = sorted(set(ba) & set(bb))
        name = f"pLDDT {lo}-{min(hi, 100)}"
        if len(ks) >= 5:
            d = paired_bootstrap(np.array([ba[k] for k in ks]), np.array([bb[k] for k in ks]))
            print_fn(line(name, d) + f"   ({label_a} {np.mean([ba[k] for k in ks]):.3f}, {label_b} {np.mean([bb[k] for k in ks]):.3f})")
            report[name] = d
        else:
            print_fn(f"  {name:<34}too few proteins ({len(ks)})")

    print_fn(f"\nDomain placement, share of pairs judged correctly, {label_a} minus {label_b}, averaged over modes")
    units_all, units_wrong, units_ok = {}, {}, {}
    by_pae = {}
    for k in accs:
        p = proteins[k]
        for (a, b), truth in p.true_pairs.items():
            key = f"{a}-{b}"
            if key not in ca[k] or key not in cb[k]:
                continue
            diff = ca[k][key] - cb[k][key]
            units_all.setdefault(k, []).append(diff)
            (units_wrong if truth["wrong"] else units_ok).setdefault(k, []).append(diff)
            by_pae.setdefault(k, []).append((_pair_pae(p, a, b), diff))

    def pline(name, d):
        return f"  {name:<34}proteins={d['n']:<3} {label_a}-{label_b}: {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"

    for name, units in (("all pairs", units_all), ("misplaced pairs (recall)", units_wrong), ("well placed pairs (specificity)", units_ok)):
        d = _cluster_boot(units)
        print_fn(pline(name, d))
        report[f"pairs:{name}"] = d
    allpae = np.array([x for v in by_pae.values() for x, _ in v])
    if len(allpae) >= 6:
        lo, hi = np.quantile(allpae, [1 / 3, 2 / 3])
        print_fn(" by between-domain PAE (mean of both directions, angstroms)")
        for name, f in ((f"low (<={lo:.1f})", lambda x: x <= lo), (f"mid ({lo:.1f} to {hi:.1f})", lambda x: lo < x <= hi), (f"high (>{hi:.1f})", lambda x: x > hi)):
            units = {k: [d for x, d in v if f(x)] for k, v in by_pae.items()}
            d = _cluster_boot(units)
            print_fn(pline(name, d))
            report[f"pair_pae:{name}"] = d

    ranked = sorted(accs, key=lambda k: sa[k] - sb[k])
    print_fn(f"\nProteins where {label_a} helps most (Spearman {label_a}-{label_b}) and least")
    print_fn(f"  {'acc':<9}{'diff':>8}{'len':>6}{'pLDDT':>7}{'dom':>5}{'misplaced':>11}")
    for k in list(reversed(ranked[-5:])) + ["..."] + ranked[:5]:
        if k == "...":
            print_fn("  ...")
            continue
        f = feats[k]
        print_fn(f"  {k:<9}{sa[k] - sb[k]:>+8.3f}{f['length']:>6.0f}{f['mean_plddt']:>7.1f}{f['n_domains']:>5.0f}{f['n_misplaced_pairs']:>8.0f}/{f['n_scored_pairs']:.0f}")
    return report
