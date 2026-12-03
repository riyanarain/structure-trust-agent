"""Command line: select, fetch, inspect, run, evaluate, demo."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .agent import RunResult, run_one
from .baselines import BASELINES
from .config import Config
from .evaluate import evaluate_method, paired_bootstrap, pooled_pair_bootstrap, wilcoxon
from .llm import CachedClient, GeminiClient, OpenAICompatClient
from .protein import load_protein
from .tools import ToolContext

MODEL_METHODS = {f"{m}:{c}" for m in ("agent", "fixed", "notools") for c in ("image", "text", "both", "seq", "struct", "matrix", "imgprof", "imgpae", "imgcontact")}
COMPARISONS = [
    ("notools:both", "pae_threshold"),
    ("fixed:both", "pae_threshold"),
    ("agent:both", "pae_threshold"),
    ("notools:text", "notools:seq"),
    ("fixed:seq", "notools:seq"),
    ("fixed:text", "fixed:seq"),
    ("fixed:seq", "pae_threshold"),
    ("agent:text", "notools:text"),
    ("agent:both", "notools:both"),
    ("fixed:image", "notools:image"),
    ("fixed:text", "notools:text"),
    ("fixed:both", "notools:both"),
    ("fixed:image", "fixed:text"),
    ("fixed:both", "fixed:text"),
    ("notools:image", "notools:text"),
    ("notools:both", "notools:text"),
    ("notools:image", "pae_threshold"),
    ("notools:text", "pae_threshold"),
    ("notools:text", "plddt_threshold"),
    ("agent:image", "agent:text"),
    ("agent:both", "agent:text"),
    ("agent:image", "pae_threshold"),
    ("agent:text", "pae_threshold"),
    ("agent:image", "plddt_threshold"),
    ("agent:image", "notools:image"),
    ("agent:image", "fixed:image"),
]


def load_all(data_dir: Path, cfg: Config, limit: int | None = None, require_pairs: bool = False) -> dict:
    proteins = {}
    for folder in sorted(p for p in data_dir.iterdir() if (p / "meta.json").exists()):
        try:
            p = load_protein(folder, cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"skip {folder.name}: {exc}")
            continue
        if require_pairs and not p.true_pairs:
            continue
        proteins[p.acc] = p
        if limit and len(proteins) >= limit:
            break
    return proteins


def cmd_select(a, cfg):
    from .data import select_candidates

    select_candidates(cfg, a.out, seed=a.seed, max_rows=a.max_rows)


def cmd_fetch(a, cfg):
    from .data import fetch_all

    fetch_all(a.manifest, a.data_dir, cfg, a.limit, retry_failed=a.retry_failed)


def cmd_inspect(a, cfg):
    proteins = load_all(Path(a.data_dir), cfg)
    rows = []
    for p in proteins.values():
        wrong = sum(v["wrong"] for v in p.true_pairs.values())
        rows.append((p.acc, p.length, len(p.domains), len(p.true_pairs), wrong, float(np.nanmean(p.true_lddt)) if p.true_lddt is not None else float("nan")))
    print(f"{'acc':<10}{'len':>6}{'domains':>9}{'scored pairs':>14}{'misplaced':>11}{'mean lDDT':>11}")
    for r in rows:
        print(f"{r[0]:<10}{r[1]:>6}{r[2]:>9}{r[3]:>14}{r[4]:>11}{r[5]:>11.2f}")
    print(f"\n{len(rows)} proteins, {sum(r[2] >= 2 for r in rows)} multi-domain, {sum(r[3] for r in rows)} scored pairs, {sum(r[4] for r in rows)} misplaced")


def make_client(a, cfg):
    model = a.model or cfg.model
    if not model:
        raise SystemExit("Pass --model (no default on purpose)")
    if a.provider == "gemini":
        inner = GeminiClient(model)
    else:
        inner = OpenAICompatClient(model, a.base_url, a.api_key)
    return CachedClient(inner, a.cache_dir)


def cmd_run(a, cfg):
    cfg.model = a.model or cfg.model
    proteins = load_all(Path(a.data_dir), cfg, a.limit, a.require_pairs)
    out = Path(a.out)
    methods = a.methods
    needs_model = any(m in MODEL_METHODS for m in methods)
    client = make_client(a, cfg) if needs_model else None
    ctx_cache: dict = {}
    images_cache: dict = {}
    release_dates = json.loads(Path(a.release_dates).read_text()) if a.release_dates else {}  # shared across proteins; filled from RCSB as Foldseek hits arrive
    out.mkdir(parents=True, exist_ok=True)
    cfg.dump(out / "config_used.json")
    for method in methods:
        mdir = out / method.replace(":", "_")
        mdir.mkdir(exist_ok=True)
        for i, (acc, p) in enumerate(proteins.items(), start=1):
            f = mdir / f"{acc}.json"
            if f.exists():
                continue
            print(f"  {method} {i}/{len(proteins)} {acc}", flush=True)
            if method in BASELINES:
                res = BASELINES[method](p, cfg)
            else:
                mode, cond = method.split(":")
                ctx = ToolContext(p, cfg, release_dates, ctx_cache)
                res = run_one(client, p, mode, cond, cfg, ctx, images_cache)
            text = json.dumps(res.to_json())  # serialize first so a failure never leaves an empty file behind
            f.write_text(text)
        print(f"{method}: done")
    if client is not None:
        print(f"model calls made: {client.calls}, cache hits: {client.hits}")


def load_results(runs: Path, method: str) -> dict[str, RunResult]:
    out = {}
    d = runs / method.replace(":", "_")
    for f in sorted(d.glob("*.json")):
        j = json.loads(f.read_text())
        r = RunResult(j["acc"], j["mode"], j["condition"])
        r.residue_trust = None if j["residue_trust"] is None else [math.nan if x is None else x for x in j["residue_trust"]]
        r.pair_judgments, r.tool_calls = j["pair_judgments"], j["tool_calls"]
        r.n_model_calls, r.error, r.final = j["n_model_calls"], j["error"], j["final"]
        out[r.acc] = r
    return out


def cmd_evaluate(a, cfg):
    runs = Path(a.runs)
    methods = sorted(d.name.replace("_", ":", 1) if d.name.split("_")[0] in ("agent", "fixed", "notools") else d.name for d in runs.iterdir() if d.is_dir())
    proteins = load_all(Path(a.data_dir), cfg, require_pairs=False)
    report = {"methods": {}, "comparisons": {}}
    for m in methods:
        res = load_results(runs, m)
        res = {k: v for k, v in res.items() if k in proteins}
        report["methods"][m] = evaluate_method(proteins, res, cfg)
    print(f"{'method':<18}{'n':>5}{'Spearman':>10}{'AUROC':>8}{'pair bal.acc':>14}{'pair acc':>10}{'tools/prot':>12}{'failed':>8}")
    for m, r in report["methods"].items():
        pm = r["pairs"]
        print(f"{m:<18}{r['n_proteins']:>5}{r['mean_spearman']:>10.3f}{r['mean_auroc']:>8.3f}{pm['balanced_accuracy']:>14.3f}{pm['accuracy']:>10.3f}{r['tools']['tool_calls_per_protein']:>12.2f}{r['tools']['failed_runs']:>8}")
    used = {m: r["tools"] for m, r in report["methods"].items() if r["tools"]["calls_by_tool"]}
    if used:
        print("\nTool use (share of runs with at least one call; calls by tool; error rate):")
        for m, t in used.items():
            print(f"  {m:<16}{t['runs_with_a_tool_call']:>6.0%}  {t['calls_by_tool']}  errors {t['tool_error_rate']:.0%}")
    for x, y in COMPARISONS:
        if x in report["methods"] and y in report["methods"]:
            px, py = report["methods"][x]["per_protein"], report["methods"][y]["per_protein"]
            accs = sorted(set(px) & set(py))
            entry = {}
            for metric in ("spearman", "pair_accuracy"):
                va = np.array([px[k][metric] for k in accs])
                vb = np.array([py[k][metric] for k in accs])
                entry[metric] = {"bootstrap": paired_bootstrap(va, vb), "wilcoxon": wilcoxon(va, vb)}
            entry["pair_balanced_accuracy"] = {"bootstrap": pooled_pair_bootstrap(report["methods"][x]["pair_rows"], report["methods"][y]["pair_rows"])}
            report["comparisons"][f"{x} vs {y}"] = entry
    if report["comparisons"]:
        print("\nPaired comparisons (mean difference, 95% bootstrap interval, Wilcoxon p):")
        for name, e in report["comparisons"].items():
            for metric, v in e.items():
                b = v["bootstrap"]
                p_text = f"  p={v['wilcoxon']['p']:.3g}" if "wilcoxon" in v else ""
                print(f"  {name:<34}{metric:<24}{b['mean_diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]  n={b['n']}{p_text}")
    (runs / "report.json").write_text(json.dumps(report, indent=1, default=float))


def _parse_spec(spec: str):
    runs, _, method = spec.partition("#")
    if not method:
        raise SystemExit(f"Use dir#method, for example runs/fs_38#fixed:text (got {spec!r})")
    return Path(runs), method


def cmd_compare(a, cfg):
    """Paired comparison of runs that live in different folders. The first spec is the reference."""
    proteins = load_all(Path(a.data_dir), cfg, require_pairs=False)
    evals = {}
    for spec in a.specs:
        runs, method = _parse_spec(spec)
        res = {k: v for k, v in load_results(runs, method).items() if k in proteins}
        evals[spec] = evaluate_method(proteins, res, cfg)
    ref = a.specs[0]
    print(f"reference: {ref}")
    for spec, r in evals.items():
        pm = r["pairs"]
        print(f"  {spec:<40} n={r['n_proteins']:<3} Spearman {r['mean_spearman']:.3f}  AUROC {r['mean_auroc']:.3f}  placement bal.acc {pm['balanced_accuracy']:.3f}  tools/prot {r['tools']['tool_calls_per_protein']:.2f}  failed {r['tools']['failed_runs']}")
    print("\nDifference from the reference (mean difference, 95% bootstrap interval)")
    rp = evals[ref]["per_protein"]
    for spec in a.specs[1:]:
        px = evals[spec]["per_protein"]
        accs = sorted(set(px) & set(rp))
        for metric in ("spearman", "pair_accuracy"):
            b = paired_bootstrap(np.array([px[k][metric] for k in accs]), np.array([rp[k][metric] for k in accs]))
            print(f"  {spec:<40}{metric:<24}{b['mean_diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]  n={b['n']}")
        b = pooled_pair_bootstrap(evals[spec]["pair_rows"], evals[ref]["pair_rows"])
        print(f"  {spec:<40}{'pair_balanced_accuracy':<24}{b['mean_diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]  n={b['n']}")


def cmd_stratify(a, cfg):
    from .stratify import stratify

    proteins = load_all(Path(a.data_dir), cfg, require_pairs=False)
    runs = Path(a.runs)
    def collect(cond):
        out = {}
        for m in a.modes:
            if (runs / f"{m}_{cond}").is_dir():
                out[m] = {k: v for k, v in load_results(runs, f"{m}:{cond}").items() if k in proteins}
        return out
    ra, rb = collect(a.a), collect(a.b)
    modes = sorted(set(ra) & set(rb))
    if not modes:
        raise SystemExit(f"No mode has both {a.a} and {a.b} in {runs}")
    print(f"{a.a} minus {a.b}; modes averaged: {', '.join(modes)}; exploratory, many strata, n is small")
    stratify(proteins, {m: ra[m] for m in modes}, {m: rb[m] for m in modes}, cfg, a.a, a.b)


def cmd_calibration(a, cfg):
    from .calibration import calibration, recalibrated

    proteins = load_all(Path(a.data_dir), cfg, require_pairs=False)
    runs = Path(a.runs)
    conds = {}
    for c in a.conds:
        by_mode = {m: {k: v for k, v in load_results(runs, f"{m}:{c}").items() if k in proteins} for m in a.modes if (runs / f"{m}_{c}").is_dir()}
        if by_mode:
            conds[c] = by_mode
    if a.ref not in conds:
        raise SystemExit(f"Reference condition {a.ref!r} has no runs in {runs}")
    print(f"modes pooled per condition: { {c: sorted(m) for c, m in conds.items()} }")
    calibration(proteins, conds, a.ref)
    recalibrated(proteins, conds, a.ref)


def cmd_probe(a, cfg):
    from .probe import TASKS, run_probe

    cfg.model = a.model or cfg.model
    proteins = load_all(Path(a.data_dir), cfg, a.limit, a.require_pairs)
    client = make_client(a, cfg)
    for task in (a.tasks or TASKS):
        run_probe(client, proteins, task, cfg, Path(a.out))
    print(f"model calls made: {client.calls}, cache hits: {client.hits}")


def cmd_probe_eval(a, cfg):
    from .probe import TASKS, evaluate_probe

    for task in (a.tasks or TASKS):
        if (Path(a.out) / task).is_dir():
            evaluate_probe(Path(a.out), task)


def cmd_demo(a, cfg):
    from .agent import build_user_message
    from .render import render_all
    from .synthetic import make_synthetic

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = make_synthetic(seed=a.seed, misplace_deg=a.misplace_deg, cfg=cfg)
    imgs = render_all(p)
    (out / "structure.png").write_bytes(imgs[0])
    (out / "pae.png").write_bytes(imgs[1])
    (out / "text_evidence.txt").write_text(build_user_message(p, "text", cfg).text)
    print(f"wrote {out}/structure.png, pae.png, text_evidence.txt")
    print("true domain pair placement:", p.true_pairs)


def cmd_figure(a, cfg):
    from .render import render_all

    p = load_protein(Path(a.data_dir) / a.acc, cfg, with_truth=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgs = render_all(p)
    (out / "example_structure.png").write_bytes(imgs[0])
    (out / "example_pae.png").write_bytes(imgs[1])
    from .render import render_extra

    for kind in ("profile", "paeview"):
        extra = render_extra(p, kind)
        if len(extra) > 2:
            (out / f"example_{kind}.png").write_bytes(extra[2])
    print(f"wrote {out}/example_structure.png and example_pae.png for {a.acc}; domains: {[(d.id, d.ranges) for d in p.domains]}; true pairs: {p.true_pairs}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="strustagent")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("select")
    s.add_argument("--out", default="data/manifest.json")
    s.add_argument("--seed", type=int, default=None, help="shuffle the eligible proteins with this seed so that fetching the first N gives a random sample")
    s.add_argument("--max-rows", type=int, default=None, help="how many UniProt rows to read before filtering (default 6 x max_proteins)")
    s.set_defaults(fn=cmd_select)

    s = sub.add_parser("fetch")
    s.add_argument("--manifest", default="data/manifest.json")
    s.add_argument("--data-dir", default="data/proteins")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--retry-failed", action="store_true", help="also retry proteins that earlier failed the coverage or identity checks")
    s.set_defaults(fn=cmd_fetch)

    s = sub.add_parser("inspect")
    s.add_argument("--data-dir", default="data/proteins")
    s.set_defaults(fn=cmd_inspect)

    s = sub.add_parser("run")
    s.add_argument("--data-dir", default="data/proteins")
    s.add_argument("--out", default="runs/pilot")
    s.add_argument("--methods", nargs="+", default=["plddt_threshold", "pae_threshold", "agent:image", "agent:text", "agent:both"])
    s.add_argument("--model", default="")
    s.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    s.add_argument("--base-url", default="http://localhost:8000/v1")
    s.add_argument("--api-key", default="EMPTY")
    s.add_argument("--cache-dir", default=".llm_cache")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--require-pairs", action="store_true", help="only proteins with at least one scoreable domain pair")
    s.add_argument("--release-dates", default=None, help="JSON {pdb_id: YYYY-MM-DD} to filter Foldseek hits newer than the cutoff")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("evaluate")
    s.add_argument("--data-dir", default="data/proteins")
    s.add_argument("--runs", default="runs/pilot")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("compare", help="paired comparison of runs in different folders, first spec is the reference (dir#method)")
    s.add_argument("specs", nargs="+")
    s.add_argument("--data-dir", default="data/proteins")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("stratify", help="where does evidence condition A beat B (exploratory)")
    s.add_argument("--runs", default="runs/pilot")
    s.add_argument("--a", default="image")
    s.add_argument("--b", default="text")
    s.add_argument("--modes", nargs="+", default=["notools", "fixed", "agent"])
    s.add_argument("--data-dir", default="data/proteins")
    s.set_defaults(fn=cmd_stratify)

    s = sub.add_parser("calibration", help="how often each condition calls a pair reliable, and AUROC of its confidence")
    s.add_argument("--runs", default="runs/pilot")
    s.add_argument("--conds", nargs="+", default=["image", "text", "both"])
    s.add_argument("--ref", default="text")
    s.add_argument("--modes", nargs="+", default=["notools", "fixed", "agent"])
    s.add_argument("--data-dir", default="data/proteins")
    s.set_defaults(fn=cmd_calibration)

    s = sub.add_parser("probe", help="perception probe: ask the model to read a number off one kind of image")
    s.add_argument("--data-dir", default="data/proteins")
    s.add_argument("--out", default="runs/probe")
    s.add_argument("--tasks", nargs="+", default=None, choices=["pae_pair", "plddt_frac", "plddt_domain"])
    s.add_argument("--model", default="")
    s.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    s.add_argument("--base-url", default="http://localhost:8000/v1")
    s.add_argument("--api-key", default="EMPTY")
    s.add_argument("--cache-dir", default=".llm_cache")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--require-pairs", action="store_true")
    s.set_defaults(fn=cmd_probe)

    s = sub.add_parser("probe-eval", help="how close the probe estimates are to the true values")
    s.add_argument("--out", default="runs/probe")
    s.add_argument("--tasks", nargs="+", default=None, choices=["pae_pair", "plddt_frac", "plddt_domain"])
    s.set_defaults(fn=cmd_probe_eval)

    s = sub.add_parser("figure", help="write the structure and PAE images for one fetched protein")
    s.add_argument("acc")
    s.add_argument("--data-dir", default="data/proteins")
    s.add_argument("--out", default="figs")
    s.set_defaults(fn=cmd_figure)

    s = sub.add_parser("demo")
    s.add_argument("--out", default="demo_out")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--misplace-deg", type=float, default=40.0)
    s.set_defaults(fn=cmd_demo)

    a = ap.parse_args(argv)
    a.fn(a, Config.load(a.config))


if __name__ == "__main__":
    main()
