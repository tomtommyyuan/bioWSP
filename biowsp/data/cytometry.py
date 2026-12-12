"""Mass cytometry (CyTOF) datasets of the Bioconductor package HDCytoData (SummarizedExperiment objects on
ExperimentHub; unpacked with R, scripts/cytometry_export.R).

  CYT-01 levine32  Levine_32dim (EH2240), bone marrow of healthy donors H1 and H2: the 14 manually gated populations
                   from the 32 `type` markers. Gated rows only: the `unassigned` rows are the parent gate and repeat
                   every gated cell (checked). Test = donor H2; train and dev = donor H1, 2:1 within each class.
  CYT-02 levine13  Levine_13dim (EH2242), one healthy bone-marrow sample: 23 of the 24 gated populations from the 13
                   markers; `Platelet` (5 cells) and `unassigned` are left out. Split 40/20/40 within each class.
  CYT-03 bcrxl     Bodenmiller_BCR_XL (EH2254), PBMCs of 8 healthy donors, reference or BCR/FcR-XL-stimulated:
                   label = condition, from the 14 `state` (phospho) markers. Donors 1-4 train, 5 dev, 6-8 test, both
                   samples of each.

Input everywhere: x = asinh(v / 5) of the task's markers, computed in float64 and stored as float32. The `none`
columns (time, cell length, DNA, viability, barcodes, file and event numbers) are never inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file
from ._splits import SEED, rscript, save, split_per_class, write_features

HUB = "https://experimenthub.bioconductor.org/fetch/{id}"
DATASETS = {  # task id: (export folder, title, ExperimentHub id, bytes, sha256 of the .rda, sha256 of exprs.npy)
    "CYT-01": ("levine32", "Levine_32dim_SE", 2240, 44_173_817,
               "e6c1af64e43e0c49a2e3d23febf7c5f4804fb231c146421639895ac0f2e87189",
               "f9996092849b688a1ccc19c021e1d5ea3f62288e4048bd33b714ae9c3c9c6818"),
    "CYT-02": ("levine13", "Levine_13dim_SE", 2242, 9_998_371,
               "769340aad928a663ef887acbc0df584bd777624a3a6864db052e8e2ca3cc036f",
               "abfb2f7c3ec0775bc0710874492492df0ed61dbc541d464b72ab0816e7ef0633"),
    "CYT-03": ("bcrxl", "Bodenmiller_BCR_XL_SE", 2254, 24_639_087,
               "954badd9d92c24b62f1f1c6bb1768f9a543236043deb6740cf8cdb5b60c82405",
               "df946248846ddf85c239290a5e1f06a38ca60c27981a7ea473131b7531851d6f"),
}
COFACTOR = 5  # x = asinh(v / COFACTOR), the standard mass-cytometry transform (HDCytoData: "asinh with cofactor = 5")
SPLITS = ("train", "dev", "test")

# Classes in a lineage order (stem and progenitor, B, T, NK, dendritic, myeloid). levine32's names are the dataset's
# population_id as stored; levine13's are its population_id without the suffix "_cells".
LEVINE32_CLASSES = ["CD34+CD38lo_HSCs", "CD34+CD38+CD123-_HSPCs", "CD34+CD38+CD123+_HSPCs", "Pro_B_cells",
                    "Pre_B_cells", "Mature_B_cells", "Plasma_B_cells", "CD4_T_cells", "CD8_T_cells", "CD16-_NK_cells",
                    "CD16+_NK_cells", "pDCs", "Monocytes", "Basophils"]
LEVINE32_TEST_DONOR, LEVINE32_DEV_DONOR = "H2", "H1"
LEVINE32_H1_SPLIT = {"train": 2 / 3, "dev": 1 / 3, "test": 0.0}  # donor H1 only, 2:1 within each class
LEVINE13_CLASSES = ["HSC", "MPP", "CMP", "GMP", "MEP", "Pre-B_I", "Pre-B_II", "Immature_B", "Mature_CD38mid_B",
                    "Mature_CD38lo_B", "Plasma_cell", "Naive_CD4+_T", "Mature_CD4+_T", "Naive_CD8+_T", "Mature_CD8+_T",
                    "NK", "Plasmacytoid_DC", "Myelocyte", "CD11b-_Monocyte", "CD11bmid_Monocyte", "CD11bhi_Monocyte",
                    "Erythroblast", "Megakaryocyte"]
LEVINE13_LEFT_OUT = ("Platelet",)  # 5 cells
LEVINE13_SPLIT = {"train": 0.4, "dev": 0.2, "test": 0.4}  # within each class
BCRXL_CLASSES = ["Reference", "BCR-XL"]  # the dataset's group_id; 1 = stimulated
BCRXL_DONORS = {"train": ("patient1", "patient2", "patient3", "patient4"), "dev": ("patient5",),
                "test": ("patient6", "patient7", "patient8")}
BCRXL_STIMULATION_MINUTES = 30  # Nowicka et al. 2017 (F1000Research 6:748 v2): "crosslinked for 30 minutes";
# Bodenmiller et al. 2012 (PMC3627543), donor experiment: "Samples were collected 30 minutes after stimulation".


def _read(task_id: str):
    """(exprs, columns, cells, source record) of one dataset: the .rda from ExperimentHub, exported once with R."""
    import pandas as pd

    name, title, eh, size, sha, npy_sha = DATASETS[task_id]
    rda = fetch(HUB.format(id=eh), raw("cyt", f"{title}.rda"), sha)
    d = raw("cyt", "export", name)
    if not (d / "cells.csv.gz").exists():
        rscript("cytometry_export.R", rda, d)
    if sha256_file(d / "exprs.npy") != npy_sha:
        raise ValueError(f"{d / 'exprs.npy'} differs from the export behind the published splits")
    V = np.load(d / "exprs.npy")
    cols = pd.read_csv(d / "columns.csv")
    cells = pd.read_csv(d / "cells.csv.gz")
    assert V.dtype == np.float64 and V.shape == (len(cells), len(cols)) and np.isfinite(V).all()
    assert (cells["cell"].to_numpy() == np.arange(len(cells))).all()
    assert (cols["col"].to_numpy() == np.arange(len(cols))).all()
    source = {"file": f"cyt/{title}.rda", "sha256": sha, "bytes": size, "url": HUB.format(id=eh),
              "experimenthub": f"EH{eh}", "package": "HDCytoData 1.32.1 (Bioconductor 3.23)"}
    return V, cols, cells, source


def _markers(cols, marker_class: str) -> tuple[list[str], np.ndarray]:
    sel = cols[cols["marker_class"] == marker_class]
    names = sel["marker_name"].astype(str).tolist()
    assert len(set(names)) == len(names), names
    return names, sel["col"].to_numpy()


def _asinh(V: np.ndarray) -> np.ndarray:
    return np.arcsinh(np.asarray(V, dtype=np.float64) / COFACTOR).astype(np.float32)


def _write(out: Path, X: np.ndarray, y: np.ndarray, parts: dict, features: list[str], n_classes: int,
           **extra: np.ndarray) -> dict:
    """Write {train,dev,test}.npz (X float32, y int64, cell = row of exprs.npy, extra columns) and features.txt;
    return the counts per split and class."""
    counts = {}
    for split in SPLITS:
        ii = np.sort(parts[split])  # items in exprs.npy row order
        save(out, split, X=X[ii], y=y[ii].astype(np.int64), cell=ii.astype(np.int64),
             **{k: v[ii] for k, v in extra.items()})
        counts[split] = np.bincount(y[ii], minlength=n_classes).tolist()
    write_features(out, features)
    return counts


def _train_quantiles(X: np.ndarray, train: np.ndarray) -> list[float]:
    """1st percentile, median and 99th percentile of x over all markers of the train cells."""
    return [round(float(v), 4) for v in np.percentile(X[train].astype(np.float64).ravel(), [1, 50, 99])]


def prepare_levine32(out: Path) -> dict:
    import pandas as pd

    V, cols, cells, source = _read("CYT-01")
    features, fcols = _markers(cols, "type")
    assert len(features) == 32
    pop = cells["population_id"].to_numpy(str)
    donor = cells["patient_id"].to_numpy(str)
    gated = pop != "unassigned"
    # The `unassigned` rows are the parent gate: every gated row reappears among them, identical in all columns and
    # with the same event_number. Use each cell once, with its label; the rest are the never-gated cells.
    ev = V[:, int(cols.index[cols["marker_name"] == "event_number"][0])]
    key = pd.DataFrame({"donor": donor, "ev": ev, "row": np.arange(len(V))})
    m = key[gated].merge(key[~gated], on=["donor", "ev"], how="left", suffixes=("_g", "_u"), validate="one_to_one")
    assert m["row_u"].notna().all() and (V[m["row_g"].to_numpy()] == V[m["row_u"].to_numpy().astype(int)]).all()
    n_never_gated = int((~gated).sum() - gated.sum())
    classes = list(LEVINE32_CLASSES)
    assert set(pop[gated]) == set(classes), sorted(set(pop[gated]) ^ set(classes))
    index = {c: k for k, c in enumerate(classes)}
    y = np.array([index.get(p, -1) for p in pop], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    parts = split_per_class(np.where(donor == LEVINE32_DEV_DONOR, y, -1), len(classes), LEVINE32_H1_SPLIT, rng)
    assert len(parts["test"]) == 0
    parts["test"] = np.flatnonzero(gated & (donor == LEVINE32_TEST_DONOR))
    X = _asinh(V[:, fcols])
    counts = _write(out, X, y, parts, features, len(classes))
    assert all(min(counts[s]) > 0 for s in SPLITS)
    return {"domain": "CYT", "citation": "Levine et al. 2015", "hdcytodata_dataset": "Levine_32dim",
            "source": "HDCytoData Levine_32dim_SE (EH2240): Levine et al. 2015, Cell 162:184 (benchmark data set 2), "
                      "mass cytometry of bone marrow of 2 healthy donors (H1, H2), 14 manually gated populations",
            "raw": source, "classes": classes, "class_population_id": {c: c for c in classes},
            "features": features, "feature_columns": [int(c) for c in fcols],
            "feature_channels": cols.loc[fcols, "channel_name"].tolist(), "asinh_cofactor": COFACTOR,
            "preprocessing": "x = asinh(v / 5) of the 32 marker_class 'type' columns, v = the untransformed exprs "
                             "assay; float64, then float32",
            "n_rows": int(len(V)), "n_gated": int(gated.sum()), "n_unassigned_rows": int((~gated).sum()),
            "n_never_gated": n_never_gated,
            "unassigned_note": "every gated row reappears among the unassigned rows (same donor, event_number and "
                               "all 39 values): unassigned is the parent gate; only gated rows are items",
            "n_donors": int(len(set(donor))), "donors": {"test": LEVINE32_TEST_DONOR, "train_dev": LEVINE32_DEV_DONOR},
            "gated_per_donor": {d: int((gated & (donor == d)).sum()) for d in sorted(set(donor))},
            "split": "test = all gated cells of donor H2; train and dev = the gated cells of donor H1, 2:1 within each "
                     "class (seed 0)",
            "split_fractions_h1": {"train": "2/3", "dev": "1/3"},
            "counts_per_split": counts, "n_per_split": {s: int(sum(counts[s])) for s in SPLITS},
            "x_train_p01_p50_p99": _train_quantiles(X, parts["train"]), "seed": SEED}


def prepare_levine13(out: Path) -> dict:
    V, cols, cells, source = _read("CYT-02")
    features, fcols = _markers(cols, "type")
    assert len(features) == 13 and len(fcols) == V.shape[1]
    pop = cells["population_id"].astype(str)
    name = pop.str.replace(r"_cells$", "", regex=True).to_numpy(str)
    gated = pop.to_numpy(str) != "unassigned"
    classes = list(LEVINE13_CLASSES)
    assert set(name[gated]) == set(classes) | set(LEVINE13_LEFT_OUT), sorted(set(name[gated]) ^ set(classes))
    index = {c: k for k, c in enumerate(classes)}
    y = np.array([index.get(p, -1) for p in name], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    parts = split_per_class(y, len(classes), LEVINE13_SPLIT, rng)
    X = _asinh(V[:, fcols])
    counts = _write(out, X, y, parts, features, len(classes))
    assert all(min(counts[s]) > 0 for s in SPLITS)
    left_out = {c: int((name == c).sum()) for c in LEVINE13_LEFT_OUT}
    return {"domain": "CYT", "citation": "Levine et al. 2015", "hdcytodata_dataset": "Levine_13dim",
            "source": "HDCytoData Levine_13dim_SE (EH2242): Levine et al. 2015, Cell 162:184 (benchmark data set 1), "
                      "mass cytometry of bone marrow of a single healthy donor, 24 manually gated populations",
            "raw": source, "classes": classes,
            "class_population_id": {c: f"{c}_cells" for c in classes},
            "features": features, "feature_columns": [int(c) for c in fcols],
            "feature_channels": cols.loc[fcols, "channel_name"].astype(str).tolist(), "asinh_cofactor": COFACTOR,
            "preprocessing": "x = asinh(v / 5) of the 13 marker_class 'type' columns, v = the untransformed exprs "
                             "assay; float64, then float32",
            "n_rows": int(len(V)), "n_gated": int(gated.sum()), "n_unassigned_left_out": int((~gated).sum()),
            "n_gated_populations": int(len(set(name[gated]))), "left_out_populations": left_out,
            "n_donors": 1, "n_samples": 1,
            "n_donors_source": "hub description: 'human bone marrow cells from a single healthy donor'; the data have "
                               "no sample, donor or condition column",
            "split": "cell-level, 40/20/40 within each class (seed 0): one sample, no grouping exists",
            "split_fractions": LEVINE13_SPLIT,
            "counts_per_split": counts, "n_per_split": {s: int(sum(counts[s])) for s in SPLITS},
            "x_train_p01_p50_p99": _train_quantiles(X, parts["train"]), "seed": SEED}


def prepare_bcrxl(out: Path) -> dict:
    V, cols, cells, source = _read("CYT-03")
    features, fcols = _markers(cols, "state")
    surface, _ = _markers(cols, "type")
    assert len(features) == 14 and len(surface) == 10
    group = cells["group_id"].to_numpy(str)
    patient = cells["patient_id"].to_numpy(str)
    sample = cells["sample_id"].to_numpy(str)
    population = cells["population_id"].to_numpy(str)
    assert set(group) == set(BCRXL_CLASSES)
    assert (sample == np.char.add(np.char.add(patient, "_"), group)).all()
    y = (group == "BCR-XL").astype(np.int64)
    donors = sorted(set(patient))
    assert sorted(sum(BCRXL_DONORS.values(), ())) == donors
    parts = {s: np.flatnonzero(np.isin(patient, BCRXL_DONORS[s])) for s in SPLITS}
    for s in SPLITS:  # both conditions of every donor
        assert all(set(group[patient == p]) == set(BCRXL_CLASSES) for p in BCRXL_DONORS[s])
    X = _asinh(V[:, fcols])
    counts = _write(out, X, y, parts, features, 2, sample_id=sample, patient_id=patient, population=population)
    per_sample = {s: {k: int((sample[parts[s]] == k).sum()) for k in sorted(set(sample[parts[s]]))} for s in SPLITS}
    return {"domain": "CYT", "citation": "Bodenmiller et al. 2012", "hdcytodata_dataset": "Bodenmiller_BCR_XL",
            "source": "HDCytoData Bodenmiller_BCR_XL_SE (EH2254): Bodenmiller et al. 2012, Nat Biotechnol 30:858; "
                      "PBMCs of 8 healthy donors, each as a reference sample and BCR/FcR-XL-stimulated (30 min), "
                      "mass cytometry with 10 surface and 14 phospho markers",
            "raw": source, "classes": BCRXL_CLASSES, "label": "group_id (the sample's condition): 1 = BCR-XL, "
                                                              "0 = Reference",
            "features": features, "feature_columns": [int(c) for c in fcols],
            "feature_channels": cols.loc[fcols, "channel_name"].tolist(), "asinh_cofactor": COFACTOR,
            "surface_markers_not_inputs": surface,
            "preprocessing": "x = asinh(v / 5) of the 14 marker_class 'state' (phospho) columns, v = the untransformed "
                             "exprs assay; float64, then float32. Surface markers, barcodes BC1-BC7, DNA, time and "
                             "cell length are not inputs",
            "stimulation_minutes": BCRXL_STIMULATION_MINUTES,
            "stimulation_sources": ["Nowicka et al. 2017, F1000Research 6:748 v2: 'crosslinked for 30 minutes with B "
                                    "cell receptor/Fc receptor known as BCR/FcR-XL'",
                                    "Bodenmiller et al. 2012 (PMC3627543): 'a mixture of anti-IgG, anti-IgM, anti-IgK, "
                                    "and anti-IgL at 10 ug/ml each (BCR/FcR-XL)'; 'Samples were collected 30 minutes "
                                    "after stimulation'"],
            "n_cells": int(len(V)), "n_donors": len(donors), "n_samples": int(len(set(sample))),
            "donors_per_split": {s: list(BCRXL_DONORS[s]) for s in SPLITS},
            "n_donors_per_split": {s: len(BCRXL_DONORS[s]) for s in SPLITS},
            "population_types": sorted(set(population)),
            "population_note": "population_id (stored as `population`) is FlowSOM + ConsensusClusterPlus on the 10 "
                               "surface markers, merged by hand (Nowicka et al. 2017): a covariate, not the label",
            "split": "by donor, both samples of each: train patient1-4, dev patient5, test patient6-8; "
                     "groups(split) = sample_id",
            "counts_per_split": counts, "n_per_split": {s: int(sum(counts[s])) for s in SPLITS},
            "cells_per_sample": per_sample,
            "x_train_p01_p50_p99": _train_quantiles(X, parts["train"]), "seed": None}


PREPARE = {"CYT-01": prepare_levine32, "CYT-02": prepare_levine13, "CYT-03": prepare_bcrxl}
