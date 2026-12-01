import json

from strustagent import data
from strustagent.config import Config


def _entries(n):
    return [{"uniprot": f"P{i}", "eligible": []} for i in range(n)]


def test_real_rejections_are_remembered_and_network_errors_are_retried(tmp_path, monkeypatch):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(_entries(3)))
    calls = []
    behavior = {"P0": True, "P1": False, "P2": ConnectionError("dns")}

    def fake(entry, data_dir, cfg, log=print):
        calls.append(entry["uniprot"])
        b = behavior[entry["uniprot"]]
        if isinstance(b, Exception):
            raise b
        return b

    monkeypatch.setattr(data, "fetch_protein", fake)
    cfg = Config()
    assert data.fetch_all(manifest, tmp_path / "d", cfg, 10, log=lambda *_: None) == 1
    assert json.loads((tmp_path / "d" / "failed.json").read_text()).keys() == {"P1"}
    calls.clear()
    behavior["P2"] = True
    assert data.fetch_all(manifest, tmp_path / "d", cfg, 10, log=lambda *_: None) == 2  # P0 again (already there) and P2
    assert "P1" not in calls and "P2" in calls
    calls.clear()
    data.fetch_all(manifest, tmp_path / "d", cfg, 10, retry_failed=True, log=lambda *_: None)
    assert "P1" in calls


def test_stops_after_repeated_errors(tmp_path, monkeypatch):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps(_entries(20)))
    calls = []

    def fake(entry, data_dir, cfg, log=print):
        calls.append(entry["uniprot"])
        raise ConnectionError("dns")

    monkeypatch.setattr(data, "fetch_protein", fake)
    data.fetch_all(manifest, tmp_path / "d", Config(), 10, log=lambda *_: None, max_consecutive_errors=5)
    assert len(calls) == 5
