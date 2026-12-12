"""DEV-01: among knockout mouse lines that die before weaning, does the homozygous embryo die before E9.5?

Source: Cacheiro et al., Nature Communications 11:655 (2020), CC BY 4.0; the gene-level source data deposited as
BioStudies S-BSST293: `SourceDataFile2_Embryo_windows.txt` (the embryo lethality window measured for every
screened line) and `SourceDataFile4_FUSIL_gene_features.txt` (gene features of the human ortholog).

One item is one mouse knockout gene with the authors' human ortholog (HGNC id), named by its Ensembl gene id. The
label is the source's `Window_Category`: `Early-gestation` (whose `Window` must be `Before E9.5`) -> 1,
`Mid-gestation` and `Late-gestation` -> 0; rows with category `-` and genes without a row in the feature table are
not items. 391 genes, 193 early.

Inputs: the ortholog's mean CRISPR (Avana) score over 485 cell lines (DepMap 18Q3); log1p of four adult GTEx
tissue expressions (TPM), of the paralogue count (>= 30 aa) and of the longest transcript length; and two masks
that are 1 where the source has a value and 0 where the training median was filled in. Every continuous input is
standardized with the training mean and standard deviation. The split sends whole paralog families to train, dev
or test (`_paralogs`), shared with GEN-01.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fetch, raw
from ._paralogs import (SPLIT_RULE, SPLITS, UNIT, hgnc_to_ensembl, no_family_in_two_splits,
                              shared_families, split_census, train_only_matrix, tsv)

SOURCE = "knockout_lethality"
URL = "https://www.ebi.ac.uk/biostudies/files/S-BSST293/"
FILES = {"SourceDataFile2_Embryo_windows.txt": "5f7c8b2073f24a4a73e8f85c0de50989969192278ed4b7d7256b72420b138e85",
         "SourceDataFile4_FUSIL_gene_features.txt": "20981f30b90b4e695c5e6d4577c566e87e375d055f50b053229c7230f11dfd2a"}
CLASSES = ["later_window", "before_e9_5"]
CATEGORIES = {"Early-gestation": 1, "Mid-gestation": 0, "Late-gestation": 0}
SAFE_GENE_FEATURES = ("TPM_Brain_Cortex", "TPM_Cells_Transformed_fibroblasts", "TPM_Ovary", "TPM_Testis",
                      "Number_paralogues_30aa", "Transcript_length_max")
MISSING = ("", "-", "NA", "N/A", "na", "nan", "NaN", ".")
EXPECTED = {"rows": 391, "positive": 193, "negative": 198}

# (feature, source column, transform, what the number is, what a larger value means)
CHANNELS: tuple[tuple[str, str, str, str, str], ...] = (
    ("avana_crispr_mean", "Avana_mean", "identity",
     "mean CRISPR (Avana) proliferation score of the human ortholog over 485 cell lines, DepMap 18Q3",
     "less growth defect when the gene is cut in cell culture (a lower, more negative score is more essential)"),
    ("log1p_tpm_brain_cortex", "TPM_Brain_Cortex", "log1p",
     "log1p of adult human brain cortex expression, TPM (GTEx, as deposited)", "more expressed in adult cortex"),
    ("log1p_tpm_transformed_fibroblasts", "TPM_Cells_Transformed_fibroblasts", "log1p",
     "log1p of transformed human fibroblast expression, TPM (GTEx, as deposited)",
     "more expressed in transformed fibroblasts"),
    ("log1p_tpm_ovary", "TPM_Ovary", "log1p",
     "log1p of adult human ovary expression, TPM (GTEx, as deposited)", "more expressed in adult ovary"),
    ("log1p_tpm_testis", "TPM_Testis", "log1p",
     "log1p of adult human testis expression, TPM (GTEx, as deposited)", "more expressed in adult testis"),
    ("log1p_paralogues_30aa", "Number_paralogues_30aa", "log1p",
     "log1p of the authors' count of paralogues aligning over at least 30 amino acids",
     "more paralogues, so more potential genetic redundancy"),
    ("log1p_transcript_length_max", "Transcript_length_max", "log1p",
     "log1p of the authors' longest annotated transcript length, bases", "a longer longest transcript"),
)
# Every channel with a missing cell belongs to exactly one block, and a block's channels share one missing pattern.
MASK_BLOCKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("measured_adult_tpm_panel", ("log1p_tpm_brain_cortex", "log1p_tpm_transformed_fibroblasts",
                                  "log1p_tpm_ovary", "log1p_tpm_testis")),
    ("measured_transcript_length", ("log1p_transcript_length_max",)),
)
FEATURES: tuple[str, ...] = tuple(c[0] for c in CHANNELS) + tuple(b[0] for b in MASK_BLOCKS)


def download() -> Path:
    for name, sha in FILES.items():
        fetch(URL + name, raw(SOURCE, name), sha)
    return raw(SOURCE)


def embryo_label(row: dict):
    """1 early, 0 later, None unresolved (`-`)."""
    cat = row["Window_Category"]
    if cat == "-":
        return None
    if cat not in CATEGORIES:
        raise ValueError(f"unrecognized embryo window category: {cat}")
    if cat == "Early-gestation" and row["Window"] != "Before E9.5":
        raise ValueError("early category disagrees with measured timing window")
    return CATEGORIES[cat]


def embryo_candidates() -> list[dict]:
    """The labelled lines joined to the gene-feature table, in source order (only the named measurements)."""
    folder = download()
    by_id = {r["HGNC_ID"]: r for r in tsv(folder / "SourceDataFile4_FUSIL_gene_features.txt")}
    out = []
    for r in tsv(folder / "SourceDataFile2_Embryo_windows.txt"):
        label = embryo_label(r)
        if label is None or r["HGNC_ID"] not in by_id:
            continue
        out.append({"mgi_id": r["MGI_ID"], "hgnc_id": r["HGNC_ID"], "label": label,
                    "Avana_mean": r["Avana_mean"],
                    **{k: by_id[r["HGNC_ID"]][k] for k in SAFE_GENE_FEATURES}})
    return out


def candidates() -> list[dict]:
    rows = embryo_candidates()
    got = {"rows": len(rows), "positive": sum(r["label"] == 1 for r in rows),
           "negative": sum(r["label"] == 0 for r in rows)}
    if got != EXPECTED:
        raise ValueError(f"DEV-01: the source tables give {got}, not {EXPECTED}")
    if len({r["hgnc_id"] for r in rows}) != len(rows):
        raise ValueError("a human gene appears twice in the DEV-01 candidates")
    return rows


def _numbers(rows: list[dict], column: str, transform: str) -> np.ndarray:
    """One source column as floats, with `np.nan` for the source's missing tokens."""
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        value = str(r[column]).strip()
        if value in MISSING:
            continue
        value = float(value)
        if transform == "log1p":
            if value < 0:
                raise ValueError(f"{column}: a negative value cannot be log1p-transformed")
            value = float(np.log1p(value))
        out[i] = value
    return out


def prepare_early_embryonic_lethality(out: Path) -> dict:
    rows = candidates()
    table, closure = shared_families()
    hgnc = hgnc_to_ensembl()
    genes = [hgnc[r["hgnc_id"]] for r in rows]
    missing_family = [g for g in genes if g not in table]
    if missing_family:
        raise ValueError(f"DEV-01: genes without a paralog family: {missing_family[:5]}")
    units = np.array([table[g][0] for g in genes])
    splits = np.array([table[g][1] for g in genes])
    y = np.array([r["label"] for r in rows], dtype=np.int64)
    is_train = splits == "train"
    channels = [c[0] for c in CHANNELS]
    panel = np.stack([_numbers(rows, c[1], c[2]) for c in CHANNELS], axis=1)
    Z, info = train_only_matrix(panel, is_train, channels, splits)

    missing = {c: ~np.isfinite(panel[:, j]) for j, c in enumerate(channels)}
    declared = {c for _, block in MASK_BLOCKS for c in block}
    unflagged = sorted(c for c in channels if missing[c].any() and c not in declared)
    if unflagged:
        raise ValueError(f"DEV-01: these channels have a missing value and no mask block: {unflagged}")
    masks, mask_info = [], {}
    for name, block in MASK_BLOCKS:
        pattern = missing[block[0]]
        if not all(np.array_equal(missing[c], pattern) for c in block):
            raise ValueError(f"DEV-01: the channels of {name} do not share one missing pattern")
        if not pattern.any():
            raise ValueError(f"DEV-01: {name} is declared but no gene is missing {block}")
        masks.append((~pattern).astype(np.float64))
        mask_info[name] = {"channels": list(block), "filled_genes": int(pattern.sum()),
                           "filled_by_split": {s: int((pattern & (splits == s)).sum()) for s in SPLITS},
                           "hgnc_ids_filled": [rows[i]["hgnc_id"] for i in np.flatnonzero(pattern)]}
    X = np.concatenate([Z] + [m[:, None] for m in masks], axis=1).astype(np.float32)

    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        take = splits == split
        if not take.any():
            raise ValueError(f"DEV-01: the family split left {split} empty")
        np.savez_compressed(out / f"{split}.npz", X=X[take], y=y[take], unit=units[take],
                            gene=np.array(genes)[take])
    (out / "features.txt").write_text("\n".join(FEATURES) + "\n")
    no_family_in_two_splits(units, splits)

    source_units = np.stack([_numbers(rows, c[1], "identity") for c in CHANNELS], axis=1)
    stats = {}
    for j, f in enumerate(channels):
        column = source_units[:, j]
        seen = np.isfinite(column) & is_train
        stats[f] = dict(info[f], train_median_source_units=float(np.median(column[seen])),
                        train_p10_p90_source_units=[float(np.percentile(column[seen], q)) for q in (10, 90)])
    for name, _ in MASK_BLOCKS:
        column = X[:, FEATURES.index(name)].astype(np.float64)
        stats[name] = {"train_fill_value": None, "train_mean": float(column[is_train].mean()),
                       "train_sd": float(column[is_train].std()),
                       "constant_in_train": bool(column[is_train].std() == 0), "missing": {s: 0 for s in SPLITS},
                       "missing_total": 0, "train_median_source_units": None, "train_p10_p90_source_units": None,
                       "train_p01_p50_p99": [float(np.percentile(column[is_train], p)) for p in (1, 50, 99)]}
    return {
        "task": "early_embryonic_lethality", "id": "DEV-01", "classes": CLASSES,
        "what": "measured knockout-embryo lethal window -> death before E9.5 (1) against a documented later window "
                "(0); one item is one gene, one independent unit is one paralog family",
        "label": {"rule": "the source's Window_Category: Early-gestation (with Window == 'Before E9.5') -> 1, "
                          "Mid-gestation and Late-gestation -> 0",
                  "negative_is": "a recorded later lethal window among preweaning-lethal lines, including "
                                 "'After E18.5'; not a healthy gene and not an unscreened gene",
                  "excluded": "the 123 rows whose window category is '-', and every gene without the authors' "
                              "human ortholog in the gene-feature table (9 lines)"},
        "features": list(FEATURES), "n_features": len(FEATURES),
        "feature_definition": {f: {"source_column": c, "transform": t, "what": w, "larger_means": d}
                               for f, c, t, w, d in CHANNELS}
                              | {n: {"source_column": None, "transform": "retained-measurement mask",
                                     "what": "1 where the source table has a value for "
                                             + " and ".join(f"`{c}`" for c in b)
                                             + ", 0 where the training median of that channel was filled in",
                                     "larger_means": "the value is a real measurement"}
                                 for n, b in MASK_BLOCKS},
        "never_inputs": ["the label", "FUSIL and every category derived from Avana_mean (Avana_mean_045)",
                         "IMPC_Viability, E95_outcome_on_aliveHOMS, Window, Window_Category and every other timing, "
                         "viability or embryo-outcome field", "the gene's identifiers (MGI, HGNC, Ensembl, symbol)",
                         "the paralog family id and the split"],
        "split": {s: split_census(units, y, splits, s) for s in SPLITS}, "split_rule": SPLIT_RULE,
        "unit": "paralog_family", "unit_definition": UNIT,
        "missing_rule": "a missing source value is filled with the training median of its channel and flagged 0 "
                        "in its measured_* mask; a gene absent from a source table is not an item",
        "mask_blocks": mask_info,
        "preprocessing": "source column -> transform -> training-median fill of a missing cell -> standardization "
                         "with the training mean and standard deviation (masks are not standardized)",
        "source": {"study": "Cacheiro et al., Nature Communications 11:655 (2020), CC BY 4.0; BioStudies S-BSST293",
                   "files": {name: {"url": URL + name, "sha256": sha} for name, sha in FILES.items()},
                   "paralog_families": {"service": "Ensembl REST, Compara release 116",
                                        "genes": closure["genes"], "families": closure["families"],
                                        "gene_groups_sha256": closure["gene_groups_sha256"]}},
        "feature_train_stats": stats,
        "feature_train_p01_p50_p99": {f: stats[f]["train_p01_p50_p99"] for f in FEATURES},
    }


PREPARE = {"DEV-01": prepare_early_embryonic_lethality}
