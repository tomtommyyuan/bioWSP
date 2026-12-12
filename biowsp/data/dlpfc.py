"""SPA-01 dlpfc_layer: the cortical layer of a Visium spot of human dorsolateral prefrontal cortex (spatialLIBD /
HumanPilot, Maynard et al. 2021, Nat Neurosci 24:425; the object is unpacked with R, scripts/dlpfc_export.R).

Labels: one experimenter's manual layer assignment (layer_guess_reordered_short, 7 classes); unassigned spots are left
out. Test = donor Br8100; dev = the first Br5292 section (sorted) with all 7 classes; train = the other sections.
x = ln(1 + 1e4 * count / total UMI count of the spot) over all 33,538 genes, float64 then float32, CSR.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fetch, raw
from ._splits import SEED, rscript, save, write_features
from ._singlecell import lognorm, read_mtx_gz, unique_symbols

RDATA = "Human_DLPFC_Visium_processedData_sce_scran_spatialLIBD.Rdata"
RDATA_URL = f"https://www.dropbox.com/s/f4wcvtdq428y73p/{RDATA}?dl=1"   # the URL spatialLIBD::fetch_data() uses
RDATA_SHA256 = "c6de58aa59c79ae45d6cc9d6c99b31eff12e2a51833c5d55b20c5ef9e53a71e3"
CLASSES = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]   # spatialLIBD layer_guess_reordered_short, in its level order
TEST_DONOR = "Br8100"                                  # test = donor Br8100 (4 sections, all 7 classes)
DEV_DONOR = "Br5292"                                   # dev = the first Br5292 section (sorted) with all 7 classes
# Facts from the primary source (Maynard et al. 2021, Nat Neurosci 24:425; PMC8095368).
PAPER = {"citation": "Maynard et al. 2021, Nat Neurosci 24:425-436, doi:10.1038/s41593-020-00787-0 (PMC8095368)",
         "spot_diameter_um": 55,       # Discussion: "the current resolution of a spatially-barcoded spot ... is 55μm"
         "mean_cells_per_spot": 3.3,   # Results: "an average of 3.3 cells per spot (IQR: 1-4)" (segmented cell bodies)
         "reference": "refdata-cellranger-GRCh38-3.0.0",  # Methods, "Visium raw data processing" (Space Ranger 1.0.0)
         "annotation": "Methods, 'Spot-level data processing': spatialLIBD app showing cytoarchitecture combined with "
                       "a t-SNE and the expression of MBP and PCP4 ('known WM and L5 marker genes'); 'a single "
                       "experimenter manually assigned each spot to a cortical layer ... for all but 352 out of the "
                       "47,681 spots'; the 352 'were located on small fragments of damaged tissue'"}


def _export() -> Path:
    d = raw("spa", "dlpfc_export")
    if not (d / "spots.csv").exists():
        rdata = fetch(RDATA_URL, raw("spa", "dlpfc_spatialLIBD", RDATA), RDATA_SHA256)
        rscript("dlpfc_export.R", rdata.parent, d, raw("spa", "experimenthub"))
    return d


def prepare_dlpfc_layer(out: Path) -> dict:
    """47,329 labelled spots (352 unlabelled dropped), 7 classes; test donor Br8100, dev one Br5292 section, train the
    other 7 sections (Br5595, which has no L1 or L2, is train only)."""
    import pandas as pd

    d = _export()
    spots = pd.read_csv(d / "spots.csv", usecols=["key", "sample_id", "subject", "layer_guess_reordered_short",
                                                   "umi_total", "discard", "in_tissue"],
                        dtype={"key": str, "sample_id": str, "subject": str, "layer_guess_reordered_short": str})
    genes = pd.read_csv(d / "genes.csv", usecols=["row", "gene_id", "gene_name"], dtype=str)
    assert spots["key"].is_unique and genes["gene_id"].is_unique and spots["in_tissue"].all()
    V = read_mtx_gz(d / "counts.mtx.gz")       # spots x genes, UMI counts
    assert V.shape == (len(spots), len(genes))
    X, total = lognorm(V)
    del V
    assert np.array_equal(total, spots["umi_total"].to_numpy(np.float64)) and (total > 0).all()
    lab = spots["layer_guess_reordered_short"]
    y = np.array([CLASSES.index(v) if isinstance(v, str) else -1 for v in lab], dtype=np.int64)
    assert set(lab.dropna().unique()) == set(CLASSES)
    section, donor = spots["sample_id"].to_numpy(str), spots["subject"].to_numpy(str)

    sec_of = {dn: sorted(set(section[donor == dn])) for dn in sorted(set(donor))}
    full = [s for s in sec_of[DEV_DONOR] if len(set(y[(section == s) & (y >= 0)])) == len(CLASSES)]
    dev_section = full[0]
    split_of = np.where(donor == TEST_DONOR, "test", np.where(section == dev_section, "dev", "train"))
    symbols, n_dup = unique_symbols(genes["gene_name"].tolist())
    write_features(out, symbols)
    counts, n_items, parts = {}, {}, {}
    for split in ("train", "dev", "test"):
        ii = np.flatnonzero((split_of == split) & (y >= 0))
        Xs = X[ii]
        save(out, split, data=Xs.data, indices=Xs.indices, indptr=Xs.indptr, shape=np.array(Xs.shape),
             y=y[ii], group=donor[ii], section=section[ii], key=spots["key"].to_numpy(str)[ii])
        counts[split] = np.bincount(y[ii], minlength=len(CLASSES)).tolist()
        n_items[split], parts[split] = int(len(ii)), ii
    labelled = np.concatenate(list(parts.values()))
    assert len(labelled) == int((y >= 0).sum())
    detected_train = np.diff(X[parts["train"]].indptr)   # training spots only
    split_sections = {s: sorted(set(section[parts[s]])) for s in parts}
    return {
        "source": "spatialLIBD fetch_data(type = 'spe'): the HumanPilot DLPFC Visium object (Maynard et al. 2021)",
        "raw": {"file": f"spa/dlpfc_spatialLIBD/{RDATA}", "sha256": RDATA_SHA256, "url": RDATA_URL},
        "classes": CLASSES, "label": "layer_guess_reordered_short (one experimenter's manual layer assignment); "
                                     "spots without one are left out",
        "paper": PAPER,
        "n_spots": int(len(spots)), "n_labelled": int((y >= 0).sum()), "n_unlabelled": int((y < 0).sum()),
        "n_donors": len(sec_of), "n_sections": int(len(set(section))), "sections_per_donor": sec_of,
        "counts_total": np.bincount(y[y >= 0], minlength=len(CLASSES)).tolist(),
        "counts_per_donor": {dn: np.bincount(y[(donor == dn) & (y >= 0)], minlength=len(CLASSES)).tolist()
                             for dn in sec_of},
        "n_discard_flag_kept": int(spots["discard"].to_numpy(bool)[y >= 0].sum()),
        "split_design": f"test = donor {TEST_DONOR}; dev = section {dev_section}, the first {DEV_DONOR} section in "
                        "sorted order with all 7 classes; train = the other labelled spots",
        "dev_section": dev_section, "split_sections": split_sections,
        "split_donors": {s: sorted(set(donor[parts[s]])) for s in parts},
        "sections_per_split": {s: len(v) for s, v in split_sections.items()},
        "counts_per_split": counts, "n_per_split": n_items,
        "n_genes": len(symbols), "n_duplicate_symbols": n_dup,
        "max_symbol_repeat": int(genes["gene_name"].value_counts().max()),
        "detected_genes_p10_median_p90": np.percentile(detected_train, [10, 50, 90]).astype(int).tolist(),
        "detected_genes_over": "training spots only",
        "median_umis": float(np.median(total[labelled])),
        "preprocessing": "x = ln(1 + 1e4 * count / total UMI count of the spot over all 33,538 genes), float64 then "
                         "float32; the scran logcounts and HVGs of the object are not used",
        "npz_arrays": "CSR parts (data, indices, indptr, shape); y int64; group = donor; section = sample_id; key",
        "seed": SEED}


PREPARE = {"SPA-01": prepare_dlpfc_layer}
