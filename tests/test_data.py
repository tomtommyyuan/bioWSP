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


@pytest.mark.parametrize("tid", list(TASKS))
def test_prepared_data_match_checksums(tid):
    if not (config.DATA / tid / "test.npz").exists():
        pytest.skip(f"{tid} is not prepared (biowsp prepare {tid})")
    assert data.verify(TASKS[tid]) == []
