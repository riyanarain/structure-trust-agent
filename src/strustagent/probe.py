"""Perception probe: can the model read a number off a picture?

Each task shows one kind of image and asks for a quantity that can be computed exactly from the prediction.
Comparing the estimate with the true value shows whether a poor judgment from images comes from not reading the figure
or from not using what was read. No experimental structure is involved.

Tasks:
  pae_pair      PAE matrix only: the mean PAE between two domains (average of both directions), in angstroms
  plddt_frac    structure render only: the percentage of residues with pLDDT below 70 (orange and yellow in the left panel)
  plddt_domain  pLDDT chart only: the mean pLDDT of each domain
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from .agent import extract_json
from .llm import Message
from .render import render_pae, render_profile, render_structure

SYSTEM = "You read quantities off scientific figures. Reply with one JSON object and no other text. Always give your best numeric estimate, even if unsure."
TASKS = ("pae_pair", "plddt_frac", "plddt_domain")


def _pair_pae(p, a: str, b: str) -> float:
    ra, rb = p.domain(a).residues, p.domain(b).residues
    return float((p.pae[np.ix_(ra, rb)].mean() + p.pae[np.ix_(rb, ra)].mean()) / 2)


def build_probe(p, task: str, cfg) -> tuple[Message, dict] | None:
    """Returns the request and the true values keyed by item, or None when the protein has nothing to ask."""
    doms = p.domains[: cfg.max_domains_in_prompt]
    listing = "\n".join(f"  {d.id}: residues {d.ranges_str()}" for d in doms)
    if task == "pae_pair":
        pairs = list(p.pairs)[:6]
        if not pairs:
            return None
        truth = {f"{a}-{b}": _pair_pae(p, a, b) for a, b in pairs}
        text = (
            "The image is the predicted aligned error (PAE) matrix of a protein, in angstroms (dark green is low error, light is high). "
            "Colored bars along the top and left edges mark domains.\n"
            f"Domains:\n{listing}\n"
            "For each domain pair below, estimate the mean PAE in angstroms over the block of the matrix where the two domains meet "
            "(average the two off-diagonal blocks).\nPairs: " + ", ".join(truth) + "\n"
            'Reply as {"estimates": [{"pair": "D1-D2", "mean_pae": 12.5}, ...]}'
        )
        return Message("user", text, [render_pae(p.pae, p.domains)]), truth
    if task == "plddt_frac":
        truth = {"frac_below_70": float((p.plddt < 70).mean() * 100)}
        text = (
            "The image shows a predicted protein structure twice. In the left panel the chain is colored by pLDDT confidence: "
            "blue above 90, cyan 70 to 90, yellow 50 to 70, orange below 50.\n"
            "Estimate the percentage of the residues, counting along the whole chain, that are colored yellow or orange (pLDDT below 70).\n"
            'Reply as {"percent_below_70": 12.0}'
        )
        return Message("user", text, [render_structure(p.coords, p.plddt, p.domains)]), truth
    if task == "plddt_domain":
        if not doms:
            return None
        truth = {d.id: float(p.plddt[d.residues].mean()) for d in doms}
        text = (
            "The image plots pLDDT (0 to 100) along the sequence of a predicted protein, with dashed lines at 50, 70 and 90. "
            "Shaded bands mark the domains.\n"
            f"Domains:\n{listing}\n"
            "Estimate the mean pLDDT over the residues of each domain.\n"
            'Reply as {"estimates": [{"domain": "D1", "mean_plddt": 85.0}, ...]}'
        )
        return Message("user", text, [render_profile(p.plddt, p.domains)]), truth
    raise ValueError(f"unknown task {task!r}; choose from {TASKS}")


def parse_probe(task: str, raw: str, truth: dict) -> dict:
    obj = extract_json(raw) or {}
    est: dict = {k: None for k in truth}

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    if task == "pae_pair":
        for item in obj.get("estimates", []) or []:
            key = str(item.get("pair", ""))
            a, _, b = key.partition("-")
            for k in (key, f"{b}-{a}"):
                if k in est:
                    est[k] = num(item.get("mean_pae"))
    elif task == "plddt_frac":
        est["frac_below_70"] = num(obj.get("percent_below_70"))
    elif task == "plddt_domain":
        for item in obj.get("estimates", []) or []:
            k = str(item.get("domain", ""))
            if k in est:
                est[k] = num(item.get("mean_plddt"))
    return est


def run_probe(client, proteins: dict, task: str, cfg, out_dir: Path, log=print) -> None:
    out = Path(out_dir) / task
    out.mkdir(parents=True, exist_ok=True)
    for i, (acc, p) in enumerate(proteins.items(), start=1):
        f = out / f"{acc}.json"
        if f.exists():
            continue
        built = build_probe(p, task, cfg)
        if built is None:
            continue
        msg, truth = built
        log(f"  {task} {i}/{len(proteins)} {acc}")
        rec = {"acc": acc, "task": task, "items": [], "error": None}
        try:
            est = parse_probe(task, client.generate(SYSTEM, [msg], json_mode=True), truth)
            rec["items"] = [{"key": k, "truth": truth[k], "estimate": est[k]} for k in truth]
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"model call failed: {exc}"
        f.write_text(json.dumps(rec))


def _cluster_spearman(by_acc: dict, n_boot: int = 3000, seed: int = 0):
    def sp(keys):
        t = np.array([x[0] for k in keys for x in by_acc[k]])
        e = np.array([x[1] for k in keys for x in by_acc[k]])
        return float(stats.spearmanr(t, e)[0]) if len(t) > 2 and np.ptp(t) > 0 and np.ptp(e) > 0 else float("nan")

    keys = list(by_acc)
    rng = np.random.default_rng(seed)
    boots = [sp([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(n_boot)]
    boots = [b for b in boots if not np.isnan(b)]
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if len(boots) > 1 else (float("nan"), float("nan"))
    return sp(keys), ci


def evaluate_probe(out_dir: Path, task: str, print_fn=print) -> dict | None:
    files = sorted((Path(out_dir) / task).glob("*.json"))
    by_acc, failed, missing, total = {}, 0, 0, 0
    for f in files:
        rec = json.loads(f.read_text())
        if rec["error"]:
            failed += 1
            continue
        for it in rec["items"]:
            total += 1
            if it["estimate"] is None:
                missing += 1
            else:
                by_acc.setdefault(rec["acc"], []).append((it["truth"], it["estimate"]))
    if not by_acc:
        print_fn(f"{task}: no usable results ({failed} failed runs)")
        return None
    t = np.array([x[0] for v in by_acc.values() for x in v])
    e = np.array([x[1] for v in by_acc.values() for x in v])
    rho, (lo, hi) = _cluster_spearman(by_acc)
    out = {
        "n_items": int(len(t)),
        "n_proteins": len(by_acc),
        "spearman": rho,
        "spearman_ci": (lo, hi),
        "mae": float(np.abs(e - t).mean()),
        "bias": float((e - t).mean()),
        "mae_constant_guess": float(np.abs(t - t.mean()).mean()),
        "truth_range": (float(t.min()), float(t.max())),
        "unanswered": missing,
        "failed_runs": failed,
    }
    print_fn(
        f"{task:<13} items={out['n_items']:<4} proteins={out['n_proteins']:<3} Spearman {rho:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
        f"MAE {out['mae']:.1f} (guessing the mean: {out['mae_constant_guess']:.1f})  bias {out['bias']:+.1f}  "
        f"truth range {out['truth_range'][0]:.0f} to {out['truth_range'][1]:.0f}  unanswered {missing}  failed {failed}"
    )
    return out
