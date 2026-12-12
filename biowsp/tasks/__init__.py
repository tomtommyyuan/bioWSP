"""The 74 BioWSP tasks in 24 biomedical domains, in catalog order.

    from biowsp.tasks import get, TASKS
    task = get("NUC-01")            # or get("splice_donor")

Each domain module defines its tasks and exports them as `TASKS`. Agent-facing cards are in `cards/<ID>.md`.
"""
from __future__ import annotations

import importlib

from ..families import Task

DOMAINS = {  # code: (module, name)
    "NUC": ("nuc", "DNA sequence function"),
    "3DG": ("g3d", "Three-dimensional genome organization"),
    "EPI": ("epi", "DNA methylation"),
    "GEN": ("gen", "Human genetics and recombination"),
    "VAR": ("var", "Human variant effects"),
    "RNA": ("rna", "RNA binding"),
    "PRO": ("pro", "Protein sequence properties"),
    "PPI": ("ppi", "Protein-protein interactions"),
    "PRT": ("prt", "Analytical proteomics"),
    "MOL": ("mol", "Small-molecule properties"),
    "GLY": ("gly", "Glycobiology"),
    "MET": ("met", "Metabolomics"),
    "DEV": ("dev", "Developmental genetics"),
    "CEL": ("cel", "Single-cell transcriptomics"),
    "CYT": ("cyt", "Mass cytometry"),
    "SPA": ("spa", "Spatial transcriptomics"),
    "PAT": ("pat", "Pathology morphometry"),
    "MIC": ("mic", "Microbiome"),
    "ECG": ("ecg", "Electrocardiography"),
    "EEG": ("eeg", "Electroencephalography"),
    "PCG": ("pcg", "Phonocardiography"),
    "GAI": ("gai", "Gait analysis"),
    "EX": ("ex", "Exercise physiology"),
    "CLN": ("cln", "Clinical measurements"),
}

TASKS: dict[str, Task] = {}
for _code, (_module, _name) in DOMAINS.items():
    for _task in importlib.import_module(f"{__name__}.{_module}").TASKS:
        assert _task.domain == _code and _task.id.startswith(_code + "-"), _task
        assert _task.id not in TASKS, f"duplicate task id {_task.id}"
        TASKS[_task.id] = _task
_BY_SLUG = {t.slug: t for t in TASKS.values()}
assert len(_BY_SLUG) == len(TASKS), "duplicate task slugs"


def get(name: str) -> Task:
    """A task by its ID (`NUC-01`) or slug (`splice_donor`)."""
    task = TASKS.get(name.upper()) or _BY_SLUG.get(name)
    if task is None:
        raise KeyError(f"unknown task {name!r}; `biowsp tasks` lists them")
    return task
