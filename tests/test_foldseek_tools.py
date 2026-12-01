import json
import os
import stat

import pytest

from strustagent.agent import run_one, system_prompt
from strustagent.config import Config
from strustagent.llm import MockClient
from strustagent.synthetic import make_synthetic, write_ca_pdb
from strustagent.tools import ToolContext, parse_pairs, run_tool

M8 = (
    "q\t1abc_A\t0.9\t0.90\t0.9\t1.0\t1.0\t0.5\t1e-5\t100\n"  # the protein's own entry: must be excluded
    "q\t2old_A\t0.8\t0.80\t0.8\t0.9\t0.9\t0.3\t1e-4\t90\n"  # released before the cutoff: kept
    "q\t3new_B\t0.7\t0.95\t0.7\t0.9\t0.9\t0.3\t1e-4\t80\n"  # released after the cutoff: dropped
)


@pytest.fixture()
def setup(tmp_path):
    fake = tmp_path / "foldseek"
    fake.write_text(f"#!/bin/sh\ncat > \"$4\" <<'EOF'\n{M8}EOF\ncp \"$2\" \"{tmp_path}/last_query.pdb\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    p = make_synthetic(seed=0, misplace_deg=60.0)
    write_ca_pdb(tmp_path / "model.pdb", p.seq, p.coords, p.plddt)
    p.model_path = str(tmp_path / "model.pdb")
    p.exclude_pdb_ids = {"1abc"}
    cfg = Config(foldseek_bin=str(fake), foldseek_db="unused", tools=["foldseek_support", "foldseek_pair_support"])
    dates = {"2old": "2012-01-01", "3new": "2023-01-01"}
    ctx = ToolContext(p, cfg, {}, {}, date_lookup=lambda ids: {i: dates[i] for i in ids if i in dates})
    return p, cfg, ctx, tmp_path


def test_region_search_filters_own_entries_and_late_releases(setup):
    p, cfg, ctx, _ = setup
    out = run_tool("foldseek_support", ctx, {"regions": [[1, 50]]})
    assert [h["target"] for h in out["results"][0]["top_hits"]] == ["2old_A"]
    assert out["results"][0]["best_tm_score"] == 0.8


def test_pair_search_queries_both_domains_together(setup):
    p, cfg, ctx, tmp = setup
    out = run_tool("foldseek_pair_support", ctx, {"pairs": [["D2", "D1"]]})  # reversed order is accepted
    assert out["results"][0]["pair"] == ["D1", "D2"]
    query = (tmp / "last_query.pdb").read_text()
    resnums = {int(line[22:26]) for line in query.splitlines() if line.startswith("ATOM")}
    d1, d2 = {int(r) + 1 for r in p.domain("D1").residues}, {int(r) + 1 for r in p.domain("D2").residues}
    assert resnums == d1 | d2


def test_date_filter_can_be_switched_off(setup):
    p, cfg, ctx, _ = setup
    cfg.foldseek_date_filter = False
    out = run_tool("foldseek_support", ctx, {"regions": [[1, 50]]})
    assert {h["target"] for h in out["results"][0]["top_hits"]} == {"2old_A", "3new_B"}


def test_results_are_cached_per_protein_and_region(setup):
    p, cfg, ctx, tmp = setup
    run_tool("foldseek_support", ctx, {"regions": [[1, 50]]})
    (tmp / "foldseek").write_text("#!/bin/sh\nexit 1\n")  # a second real call would now fail
    assert run_tool("foldseek_support", ctx, {"regions": [[1, 50]]})["results"][0]["best_tm_score"] == 0.8


def test_pair_arguments_are_validated(setup):
    p, *_ = setup
    assert parse_pairs({"pairs": [["D1", "D2"]]}, p) == [("D1", "D2")]
    for bad in ({}, {"pairs": [["D1", "D9"]]}, {"pairs": [["D1"]]}):
        with pytest.raises(ValueError):
            parse_pairs(bad, p)


def test_fixed_mode_passes_pairs_to_the_pair_tool(setup):
    p, cfg, ctx, _ = setup
    final = json.dumps({"action": "final", "segments": [{"start": 1, "end": p.length, "trust": 0.5}], "domain_pairs": []})
    r = run_one(MockClient([final]), p, "fixed", "text", cfg, ctx)
    assert r.error is None
    by_tool = {c["tool"]: c for c in r.tool_calls}
    assert all(c["ok"] for c in r.tool_calls), r.tool_calls
    assert by_tool["foldseek_pair_support"]["args"] == {"pairs": [["D1", "D2"]]}
    assert "regions" in by_tool["foldseek_support"]["args"]


def test_prompt_policy_and_tool_listing():
    tools = ["foldseek_pair_support", "esm2_plausibility"]
    optional = system_prompt(True, tools, "optional")
    encouraged = system_prompt(True, tools, "encouraged")
    assert "use at least one tool" not in optional and "use at least one tool" in encouraged
    assert "foldseek_pair_support:" in optional and "foldseek_support:" not in optional
    assert system_prompt(False, tools, "encouraged").count("No tools are available") == 1
    # evidence given in the prompt never names pLDDT or PAE as a tool
    assert "pae" not in " ".join(tools).lower()


def test_hits_are_deduplicated_per_pdb_entry():
    from strustagent.tools import parse_foldseek_m8

    m8 = "".join(f"q\t{t}\t0.9\t{tm}\t0.9\t1.0\t1.0\t0.5\t1e-5\t100\n" for t, tm in [("5wer-assembly1_C", 0.7), ("5wer-assembly2_F", 0.69), ("5opi-assembly1_C", 0.6)])
    hits = parse_foldseek_m8(m8, set(), 5)
    assert [h["target"] for h in hits] == ["5wer-assembly1_C", "5opi-assembly1_C"]


def test_fixed_mode_queries_whole_protein_and_domain_spans(setup):
    p, cfg, ctx, _ = setup
    final = json.dumps({"action": "final", "segments": [{"start": 1, "end": p.length, "trust": 0.5}], "domain_pairs": []})
    r = run_one(MockClient([final]), p, "fixed", "text", cfg, ctx)
    regions = [c for c in r.tool_calls if c["tool"] == "foldseek_support"][0]["args"]["regions"]
    assert regions[0] == [1, p.length]
    assert regions[1:] == [[int(d.residues.min()) + 1, int(d.residues.max()) + 1] for d in p.domains]
