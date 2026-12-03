import json

from strustagent.config import Config
from strustagent.llm import MockClient
from strustagent.probe import TASKS, build_probe, evaluate_probe, parse_probe, run_probe
from strustagent.synthetic import make_synthetic


def test_probe_truths_and_parsing():
    cfg = Config()
    p = make_synthetic(seed=0, misplace_deg=50.0)
    for task in TASKS:
        built = build_probe(p, task, cfg)
        assert built is not None
        msg, truth = built
        assert len(msg.images) == 1 and truth
    msg, truth = build_probe(p, "pae_pair", cfg)
    est = parse_probe("pae_pair", json.dumps({"estimates": [{"pair": "D2-D1", "mean_pae": 9.0}]}), truth)
    assert est == {"D1-D2": 9.0}  # reversed pair names are accepted
    assert parse_probe("plddt_frac", "not json", {"frac_below_70": 1.0}) == {"frac_below_70": None}


def test_probe_run_and_evaluate(tmp_path):
    cfg = Config()
    proteins = {f"P{i}": make_synthetic(seed=70 + i, misplace_deg=50.0, acc=f"P{i}") for i in range(6)}
    perfect = []
    for p in proteins.values():
        _, truth = build_probe(p, "plddt_domain", cfg)
        perfect.append(json.dumps({"estimates": [{"domain": k, "mean_plddt": v} for k, v in truth.items()]}))
    run_probe(MockClient(perfect), proteins, "plddt_domain", cfg, tmp_path, log=lambda *_: None)
    out = evaluate_probe(tmp_path, "plddt_domain", print_fn=lambda *_: None)
    assert out["mae"] < 1e-9 and out["failed_runs"] == 0 and out["n_proteins"] == 6
