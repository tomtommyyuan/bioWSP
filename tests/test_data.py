"""Data preparation: every task has a preparer and published checksums; prepared data, where present, match them."""
from __future__ import annotations

import pytest

from biowsp import config, data
from biowsp.tasks import TASKS


def test_every_task_has_a_preparer_and_checksums():
    assert set(data.preparers()) == set(TASKS)
    assert set(data.CHECKSUMS) == set(TASKS)
    for tid, c in data.CHECKSUMS.items():
        assert {"train", "dev", "test"} <= set(c["splits"]), tid


def test_download_checks_every_file(tmp_path, monkeypatch):
    import hashlib
    import io
    import json
    import urllib.request

    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    hub = {"NUC-01/train.npz": b"arrays", "NUC-01/meta.json": b"{}\n"}
    listing = [{"path": "NUC-01/train.npz", "oid": "-", "lfs": {"oid": hashlib.sha256(b"arrays").hexdigest()}},
               {"path": "NUC-01/meta.json", "oid": hashlib.sha1(b"blob 3\0{}\n").hexdigest()}]
    requests = []

    def urlopen(req, timeout):
        requests.append(req)
        if "/api/datasets/" in req.full_url:
            return io.BytesIO(json.dumps(listing).encode())
        return io.BytesIO(hub[req.full_url.split("/resolve/main/")[1]])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    data.download(TASKS["NUC-01"])
    assert (tmp_path / "NUC-01" / "train.npz").read_bytes() == b"arrays"
    assert all(r.unredirected_hdrs["Authorization"] == "Bearer hf_test" for r in requests)    # not sent on redirects
    for name, bad in (("meta.json", b"{1}\n"), ("train.npz", b"arrayz")):
        (tmp_path / "NUC-01" / name).unlink()
        hub[f"NUC-01/{name}"] = bad
        with pytest.raises(ValueError, match="differs from the published file"):
            data.download(TASKS["NUC-01"])
        assert not (tmp_path / "NUC-01" / name).exists()
    with pytest.raises(SystemExit, match="biowsp prepare MET-03"):
        data.download(TASKS["MET-03"])


@pytest.mark.parametrize("tid", list(TASKS))
def test_prepared_data_match_checksums(tid):
    if not (config.DATA / tid / "test.npz").exists():
        pytest.skip(f"{tid} is not prepared (biowsp prepare {tid})")
    assert data.verify(TASKS[tid]) == []
