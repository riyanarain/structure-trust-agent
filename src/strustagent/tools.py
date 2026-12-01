"""Tools the agent can call: Foldseek structural support and ESM-2 sequence plausibility.

Deliberately there is no tool that returns pLDDT or PAE numbers. That would hand the numbers to the image
condition and defeat the image versus text comparison.

Leakage control for Foldseek: hits to any PDB entry cross-referenced to the protein's UniProt accession are removed,
so the held-out experimental structure cannot be found. Homologs deposited after the AlphaFold cutoff can still
appear. Pass `release_dates` (a {pdb_id: "YYYY-MM-DD"} map) to also drop every hit newer than the cutoff.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config

TOOL_DOC_TEXT = {
    "foldseek_support": """\
foldseek_support: search experimentally solved structures for matches to regions of the predicted structure.
  args: {"regions": [[start, end], ...]}   (1-based inclusive residue ranges, at most 4 regions)
  returns, per region: top hits (one per PDB entry) with TM-score, query coverage, and sequence identity. A high TM-score over most of a
  region means similar experimental structures exist for that region. It says nothing about how regions sit relative to each other.
""",
    "foldseek_pair_support": """\
foldseek_pair_support: search experimentally solved structures for matches to two domains taken together, to see whether
  a similar arrangement of the two domains is known.
  args: {"pairs": [["D1", "D2"], ...]}   (domain ids exactly as listed in the task, at most 3 pairs)
  returns, per pair: top hits with TM-score (normalized by the length of both domains together), query coverage, and sequence identity.
  A TM-score above about 0.5 over both domains means a known structure arranges them in a similar way, which supports the placement.
  A low score is weak evidence, because many pairs have no known homolog.
""",
    "esm2_plausibility": """\
esm2_plausibility: score how plausible each region's amino acid sequence is under the ESM-2 protein language model.
  args: {"regions": [[start, end], ...]}   (1-based inclusive, at most 4 regions; use [1, <length>] for the whole protein)
  returns, per region: mean log-probability of the true residues and the mean probability. Low values mean the sequence looks unusual,
  which is common in disordered or poorly conserved regions.
""",
}


def tool_docs(names) -> str:
    return "".join(TOOL_DOC_TEXT[n] for n in names)


TOOL_DOCS = tool_docs(list(TOOL_DOC_TEXT))  # kept for backward compatibility


def parse_regions(args: dict, length: int, limit: int = 4) -> list[tuple[int, int]]:
    regions = args.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError('args must contain a non-empty "regions" list')
    out = []
    for r in regions[:limit]:
        a, b = int(r[0]), int(r[1])
        if not (1 <= a <= b <= length):
            raise ValueError(f"region {a}-{b} is outside 1-{length}")
        out.append((a, b))
    return out


@dataclass
class ToolContext:
    protein: object
    cfg: Config
    release_dates: dict[str, str] | None = None
    cache: dict | None = None
    date_lookup: object = None  # callable(list[str]) -> {pdb_id_lower: "YYYY-MM-DD"}; defaults to an RCSB query


def parse_foldseek_m8(text: str, exclude: set[str], top_k: int, release_dates=None, cutoff: str | None = None) -> list[dict]:
    """Columns: query,target,alntmscore,qtmscore,ttmscore,qcov,tcov,fident,evalue,bits"""
    hits = []
    for line in text.strip().splitlines():
        f = line.split("\t")
        if len(f) < 10:
            continue
        pdb = f[1][:4].lower()
        if pdb in exclude:
            continue
        if release_dates and cutoff and release_dates.get(pdb, "0000-00-00") > cutoff:
            continue
        hits.append(
            {
                "target": f[1],
                "tm_score": round(float(f[3]), 3),  # query-normalized TM-score
                "query_coverage": round(float(f[5]), 3),
                "seq_identity": round(float(f[7]), 3),
                "evalue": float(f[8]),
            }
        )
    hits.sort(key=lambda h: -h["tm_score"])
    seen, unique = set(), []
    for h in hits:  # the database lists every assembly of an entry, so keep only the best hit per PDB entry
        pid = h["target"][:4].lower()
        if pid not in seen:
            seen.add(pid)
            unique.append(h)
    return unique[:top_k]


def m8_pdb_ids(text: str) -> set[str]:
    return {line.split("\t")[1][:4].lower() for line in text.strip().splitlines() if line.count("\t") >= 9}


def _rcsb_dates(ids: list[str]) -> dict[str, str]:
    from .data import _rcsb_entry_info

    info = _rcsb_entry_info([i.upper() for i in ids])
    return {i.lower(): v["release_date"] for i, v in info.items()}


def ensure_release_dates(ctx: ToolContext, ids: set[str]) -> None:
    """Fill ctx.release_dates for every id. An id RCSB does not know gets a far-future date, so it is dropped."""
    if ctx.release_dates is None:
        ctx.release_dates = {}
    missing = sorted(i for i in ids if i not in ctx.release_dates)
    if not missing:
        return
    found = (ctx.date_lookup or _rcsb_dates)(missing)
    for i in missing:
        ctx.release_dates[i] = found.get(i, "9999-12-31")


def _write_residue_pdb(model_path: str, residues: set[int], out: Path) -> None:
    from Bio.PDB import PDBIO, PDBParser, Select

    class Keep(Select):
        def accept_residue(self, residue):  # noqa: N802
            return residue.id[1] in residues

    s = PDBParser(QUIET=True).get_structure("m", model_path)
    io = PDBIO()
    io.set_structure(s)
    io.save(str(out), Keep())


def _foldseek_query(ctx: ToolContext, residues: set[int]) -> list[dict]:
    """Run one Foldseek search for the given residues of the predicted model and return filtered top hits."""
    cfg, p = ctx.cfg, ctx.protein
    if not cfg.foldseek_db:
        raise RuntimeError("foldseek_db is not set in the config")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        q, out = tmp / "q.pdb", tmp / "out.m8"
        _write_residue_pdb(p.model_path, residues, q)
        cmd = [
            cfg.foldseek_bin, "easy-search", str(q), cfg.foldseek_db, str(out), str(tmp / "tmp"),
            "--alignment-type", "1", "-e", "0.001", "--max-seqs", "200", "-v", "1",
            "--format-output", "query,target,alntmscore,qtmscore,ttmscore,qcov,tcov,fident,evalue,bits",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
        text = out.read_text() if out.exists() else ""
    if cfg.foldseek_date_filter:
        ensure_release_dates(ctx, m8_pdb_ids(text) - p.exclude_pdb_ids)
    return parse_foldseek_m8(text, p.exclude_pdb_ids, cfg.foldseek_top_k, ctx.release_dates if cfg.foldseek_date_filter else None, cfg.pdb_release_after)


def _cached(ctx: ToolContext, key: tuple, fn):
    if ctx.cache is not None and key in ctx.cache:
        return ctx.cache[key]
    res = fn()
    if ctx.cache is not None:
        ctx.cache[key] = res
    return res


def foldseek_support(ctx: ToolContext, args: dict) -> dict:
    p = ctx.protein
    results = []
    for a, b in parse_regions(args, p.length):
        def run(a=a, b=b):
            hits = _foldseek_query(ctx, set(range(a, b + 1)))
            return {"region": [a, b], "top_hits": hits, "best_tm_score": hits[0]["tm_score"] if hits else None}

        results.append(_cached(ctx, ("foldseek", p.acc, a, b), run))
    return {"results": results}


def parse_pairs(args: dict, p, limit: int = 3) -> list[tuple[str, str]]:
    pairs = args.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError('args must contain a non-empty "pairs" list such as [["D1", "D2"]]')
    valid = {frozenset(x): x for x in p.pairs}
    out = []
    for item in pairs[:limit]:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or frozenset(item) not in valid:
            raise ValueError(f"{item!r} is not one of the listed domain pairs: {[list(x) for x in p.pairs]}")
        out.append(valid[frozenset(item)])
    return out


def foldseek_pair_support(ctx: ToolContext, args: dict) -> dict:
    p = ctx.protein
    results = []
    for a, b in parse_pairs(args, p):
        def run(a=a, b=b):
            residues = {int(r) + 1 for r in list(p.domain(a).residues) + list(p.domain(b).residues)}  # 0-based indices -> residue numbers
            hits = _foldseek_query(ctx, residues)
            return {"pair": [a, b], "top_hits": hits, "best_tm_score": hits[0]["tm_score"] if hits else None}

        results.append(_cached(ctx, ("foldseek_pair", p.acc, a, b), run))
    return {"results": results}


_ESM = {}


def _esm_logprobs(seq: str, model_name: str) -> np.ndarray:
    """Log-probability of the true residue at each position from one unmasked forward pass (a fast approximation to masked marginals)."""
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    if model_name not in _ESM:
        _ESM[model_name] = (AutoTokenizer.from_pretrained(model_name), EsmForMaskedLM.from_pretrained(model_name).eval())
    tok, model = _ESM[model_name]
    out = np.zeros(len(seq))
    # ESM-2 handles up to 1022 residues, so score long proteins in overlapping windows
    win, step = 1000, 500
    starts = list(range(0, max(1, len(seq) - win + step), step)) or [0]
    acc = np.zeros(len(seq))
    cnt = np.zeros(len(seq))
    for s in starts:
        chunk = seq[s : s + win]
        enc = tok(chunk, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits[0, 1:-1]
        lp = torch.log_softmax(logits, dim=-1)
        ids = enc["input_ids"][0, 1:-1]
        vals = lp[torch.arange(len(ids)), ids].numpy()
        acc[s : s + len(chunk)] += vals
        cnt[s : s + len(chunk)] += 1
    out = acc / np.maximum(cnt, 1)
    return out


def esm2_plausibility(ctx: ToolContext, args: dict) -> dict:
    p, cfg = ctx.protein, ctx.cfg
    key = ("esm", p.acc)
    cache = ctx.cache if ctx.cache is not None else {}
    if key not in cache:
        cache[key] = _esm_logprobs(p.seq, cfg.esm_model)
    lp = cache[key]
    results = []
    for a, b in parse_regions(args, p.length):
        seg = lp[a - 1 : b]
        results.append({"region": [a, b], "mean_logprob": round(float(seg.mean()), 3), "mean_prob": round(float(np.exp(seg).mean()), 3)})
    return {"results": results, "whole_protein_mean_logprob": round(float(lp.mean()), 3)}


TOOLS = {"foldseek_support": foldseek_support, "foldseek_pair_support": foldseek_pair_support, "esm2_plausibility": esm2_plausibility}


def run_tool(name: str, ctx: ToolContext, args: dict) -> dict:
    enabled = [t for t in ctx.cfg.tools if t in TOOLS]
    if name not in enabled:
        raise KeyError(f"unknown tool {name!r}; available: {sorted(enabled)}")
    return TOOLS[name](ctx, args)
