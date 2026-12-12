"""Release commands must fail visibly when they cannot perform the requested check."""
import pytest

from biowsp import cli, config, reproduce
from biowsp.harness import agents, score


@pytest.mark.parametrize("argv", [
    ["verify"], ["prepare"], ["download", "PAT-01", "--all"],
    ["run", "PAT-01", "--agent", "codex", "--max-usd", "1"],
])
def test_invalid_options(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


def test_failed_session_is_not_scored(tmp_path, monkeypatch):
    for name in ("DATA", "RUNS", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name)
    (config.DATA / "PAT-01").mkdir(parents=True)
    (config.DATA / "PAT-01" / "test.npz").touch()
    monkeypatch.setattr(agents, "run", lambda *a, **kw: {"outcome": "request_failed"})
    monkeypatch.setattr(score, "score_run", lambda rid: pytest.fail("scored a failed session"))
    assert cli.main(["run", "PAT-01", "--agent", "gemini"]) == 1


def test_failed_score_returns_nonzero(monkeypatch):
    monkeypatch.setattr(score, "score_run", lambda rid: {
        "primary": "auroc", "run_id": rid, "final": {"error": "build failed"},
    })
    assert cli.main(["score", "example"]) == 1


def test_reproduce_rejects_incomplete_records(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce, "RESULTS", tmp_path)
    (tmp_path / "runs.csv").write_text("task,agent,budget,run\n")
    with pytest.raises(SystemExit, match="12 distinct runs"):
        cli.main(["reproduce", "PAT-01"])


def test_reproduce_rejects_nonfinite_score(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "PAT-01").mkdir()
    (tmp_path / "PAT-01" / "test.npz").touch()
    monkeypatch.setattr(score, "score_file", lambda *a: {"test": {"auroc": float("nan")}})
    with pytest.raises(SystemExit, match="non-finite test score"):
        cli.main(["reproduce", "PAT-01"])
