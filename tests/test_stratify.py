import numpy as np

from strustagent.agent import RunResult, build_user_message
from strustagent.config import Config
from strustagent.stratify import stratify
from strustagent.synthetic import make_synthetic


def _fake(p, noise, seed):
    rng = np.random.default_rng(seed)
    r = RunResult(p.acc, "notools", "x")
    r.residue_trust = list(np.clip(np.nan_to_num(p.true_lddt, nan=0.5) + rng.normal(scale=noise, size=p.length), 0, 1))
    for (a, b), t in p.true_pairs.items():
        r.pair_judgments[f"{a}-{b}"] = {"reliable": not t["wrong"], "confidence": 0.9}
    return r


def test_seq_condition_has_sequence_and_no_structure_evidence():
    p = make_synthetic(seed=0)
    m = build_user_message(p, "seq", Config())
    assert p.seq in m.text and not m.images
    assert "pLDDT" not in m.text and "PAE" not in m.text


def test_stratify_runs_and_finds_the_better_condition():
    cfg = Config()
    proteins = {f"P{i}": make_synthetic(seed=10 + i, misplace_deg=50.0, acc=f"P{i}") for i in range(9)}
    good = {"notools": {k: _fake(p, 0.05, 1) for k, p in proteins.items()}}
    bad = {"notools": {k: _fake(p, 0.6, 2) for k, p in proteins.items()}}
    lines = []
    rep = stratify(proteins, good, bad, cfg, "good", "bad", print_fn=lines.append)
    assert rep["all"]["mean_diff"] > 0.2
    assert any("by mean_plddt" in x for x in lines)


def test_extra_image_conditions_and_calibration():
    from strustagent.calibration import calibration

    cfg = Config()
    p = make_synthetic(seed=0, misplace_deg=50.0)
    for cond in ("imgprof", "imgpae"):
        m = build_user_message(p, cond, cfg)
        assert len(m.images) == 3 and "Image 3" in m.text and "Three images follow" in m.text
    proteins = {f"P{i}": make_synthetic(seed=30 + i, misplace_deg=50.0, acc=f"P{i}") for i in range(8)}
    good = {"notools": {k: _fake(p, 0.05, 1) for k, p in proteins.items()}}
    optimistic = {"notools": {k: _fake(p, 0.05, 1) for k, p in proteins.items()}}
    for res in optimistic["notools"].values():
        for j in res.pair_judgments.values():
            j["reliable"] = True  # always says reliable
    lines = []
    out = calibration(proteins, {"text": good, "image": optimistic}, "text", n_boot=200, print_fn=lines.append)
    assert out["image"]["says_reliable"] == 1.0 and out["text"]["says_reliable"] < 1.0


def test_component_and_contact_conditions():
    cfg = Config()
    p = make_synthetic(seed=0, misplace_deg=50.0)
    counts = {c: len(build_user_message(p, c, cfg).images) for c in ("image", "struct", "matrix", "imgprof", "imgpae", "imgcontact", "both", "text")}
    assert counts == {"image": 2, "struct": 1, "matrix": 1, "imgprof": 3, "imgpae": 3, "imgcontact": 3, "both": 2, "text": 0}
    assert "One image follows" in build_user_message(p, "struct", cfg).text


def test_recalibration_closes_a_pure_threshold_gap():
    from strustagent.calibration import recalibrated

    proteins = {f"P{i}": make_synthetic(seed=50 + i, misplace_deg=50.0, acc=f"P{i}") for i in range(10)}
    good = {"notools": {k: _fake(p, 0.05, 1) for k, p in proteins.items()}}
    shifted = {"notools": {k: _fake(p, 0.05, 1) for k, p in proteins.items()}}
    for res in shifted["notools"].values():
        for j in res.pair_judgments.values():
            j["confidence"] = 0.9
            j["reliable"] = True
    out = recalibrated(proteins, {"text": good, "image": shifted}, "text", n_boot=100, print_fn=lambda *_: None)
    assert out["image"]["own"] <= 0.5 + 1e-9
