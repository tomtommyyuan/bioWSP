"""Visium spots of six primary breast cancers (Wu et al. 2021): SPA-04.

The label is the pathologist's annotation of each spot (the deposit's `Classification`), harmonised to three
compartments that at least four of the six patients have: invasive cancer, stroma, lymphocytes (`harmonise`); all
other spots are left out and counted. The input is gene expression only, x = ln(1 + 1e4 * count / total count of
the spot) over the genes all six count matrices share. Patients are the units: train is the two patients with the
most labelled spots, dev the largest of the others in which all three compartments occur, test the remaining three.
"""
from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCES = {  # file under $BIOWSP_RAW: (url, sha256)
    "spa/wu_zenodo_4739739/filtered_count_matrices.tar.gz": (
        "https://zenodo.org/records/4739739/files/filtered_count_matrices.tar.gz?download=1",
        "57531d348b7c2ae9c5cd6b6c3bf36ce2850945565f8aa381c7edc5b7fc4e4e1e"),
    "spa/wu_zenodo_4739739/metadata.tar.gz": (
        "https://zenodo.org/records/4739739/files/metadata.tar.gz?download=1",
        "beb8c05063f279fef805349ee8cc0714957576fbfb4af7c119dc46ec5cc8bea3"),
}
CLASSES = ["invasive_cancer", "stroma", "lymphocytes"]
SEED = 0


def harmonise(label) -> int:
    """The deposit's `Classification` -> class index, -1 for a spot that is left out."""
    if not isinstance(label, str):
        return -1
    if label.startswith("Invasive cancer") or label == "Cancer trapped in lymphocyte aggregation":
        return 0
    if label == "Stroma":
        return 1
    if label in ("Lymphocytes", "TLS"):
        return 2
    return -1


def assign_patients(counts: dict[str, list[int]]) -> dict[str, str]:
    """patient -> split, from the labelled spots per class of each patient (no outcome is used).

    Train: the two patients with the most labelled spots. Dev: of the others, the largest in which every class
    occurs. Test: the rest. Ties go to the patient id that sorts first."""
    order = sorted(counts, key=lambda p: (-sum(counts[p]), p))
    split = {p: "train" for p in order[:2]}
    full = [p for p in order[2:] if all(c > 0 for c in counts[p])]
    if not full:
        raise ValueError("no patient outside the training pair has every class")
    split[full[0]] = "dev"
    split |= {p: "test" for p in order[2:] if p != full[0]}
    return split


def _log1p32(a: np.ndarray) -> np.ndarray:
    """log1p computed in float64, rounded to float32 (float32 log1p differs between platforms in the last bit)."""
    return np.log1p(np.asarray(a, dtype=np.float64)).astype(np.float32)


def _lognorm(V):
    """(X, total): x = ln(1 + 1e4 * v / sum of v over the spot's genes), float32 CSR."""
    import scipy.sparse as sp

    V = sp.csr_matrix(V, dtype=np.float64)
    total = np.asarray(V.sum(axis=1)).ravel()
    inv = np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)
    X = sp.csr_matrix(V.multiply(inv[:, None]) * 1e4)
    X.data = _log1p32(X.data)
    X = sp.csr_matrix(X, dtype=np.float32)
    X.eliminate_zeros()
    return X, total


def _extract() -> Path:
    """Both archives, unpacked once next to them. The deposit's `*.tsv.gz` and `*.mtx.gz` members are plain text."""
    dest = raw("spa", "wu_zenodo_4739739", "extracted")
    done = dest / ".done"
    if not done.exists():
        dest.mkdir(parents=True, exist_ok=True)
        for name, (url, sha) in SOURCES.items():
            with tarfile.open(fetch(url, raw(name), sha), "r:gz") as t:
                t.extractall(dest, filter="data")
        done.write_text("ok\n")
    return dest


def prepare_breast_histology_compartment(out: Path) -> dict:
    import pandas as pd
    import scipy
    import scipy.io
    import scipy.sparse as sp

    ext = _extract()
    meta_files = sorted((ext / "metadata").glob("*_metadata.csv"))
    patients = [f.name.split("_")[0] for f in meta_files]
    genes, mats, labs, raw_labels, subtype = {}, {}, {}, {}, {}
    for p, f in zip(patients, meta_files):
        d = ext / "filtered_count_matrices" / f"{p}_filtered_count_matrix"
        md = pd.read_csv(f, index_col=0)
        bc = [ln.strip() for ln in open(d / "barcodes.tsv.gz", encoding="utf-8")]  # plain text despite the names
        genes[p] = [ln.strip().split("\t")[0] for ln in open(d / "features.tsv.gz", encoding="utf-8")]
        with open(d / "matrix.mtx.gz", "rb") as fh:       # a handle, not the path: scipy would gunzip by the name
            V = sp.csr_matrix(scipy.io.mmread(fh).T, dtype=np.float64)                   # spots x genes, UMI counts
        assert V.shape == (len(bc), len(genes[p])) and list(md.index) == bc and len(set(genes[p])) == len(genes[p])
        assert set(md["patientid"].astype(str)) == {p}
        mats[p], _ = _lognorm(V)
        raw_labels[p] = md["Classification"]
        labs[p] = np.array([harmonise(v) for v in md["Classification"]], dtype=np.int64)
        subtype[p] = str(md["subtype"].iloc[0])
    shared = set.intersection(*(set(g) for g in genes.values()))
    feats = [g for g in genes[patients[0]] if g in shared]                 # the first patient's order
    counts = {p: np.bincount(labs[p][labs[p] >= 0], minlength=len(CLASSES)).tolist() for p in patients}
    split = assign_patients(counts)
    (out / "features.txt").write_text("\n".join(feats) + "\n")
    per, detected = {}, None
    for s in ("train", "dev", "test"):
        Xs, ys, gs = [], [], []
        for p in patients:
            if split[p] != s:
                continue
            col = {g: i for i, g in enumerate(genes[p])}
            k = labs[p] >= 0
            Xs.append(mats[p][k][:, [col[g] for g in feats]])
            ys.append(labs[p][k])
            gs += [p] * int(k.sum())
        X = sp.vstack(Xs).tocsr().astype(np.float32)
        y = np.concatenate(ys)
        np.savez_compressed(out / f"{s}.npz", data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape),
                            y=y, group=np.array(gs))
        per[s] = {"n": int(len(y)), "units": len(set(gs)), "patients": sorted(set(gs)),
                  "counts": np.bincount(y, minlength=len(CLASSES)).tolist()}
        if s == "train":
            detected = np.diff(X.indptr)
    left = {}
    for p in patients:
        for v in raw_labels[p][labs[p] < 0].fillna("(no annotation)"):
            left[v] = left.get(v, 0) + 1
    return {"task": "breast_histology_compartment",
            "source": {"name": "Wu et al. 2021 (Nat Genet 53:1334), Zenodo doi:10.5281/zenodo.4739739, version 1 "
                               "(2021-06-05), CC BY 4.0: Visium spatial transcriptomics of six primary breast cancers; "
                               "filtered count matrices and spot metadata",
                       "files": {name: sha for name, (_, sha) in SOURCES.items()}},
            "classes": CLASSES, "label": "metadata `Classification`, the pathological annotation of each spot, "
                                         "harmonised by biowsp.data.breast_visium.harmonise",
            "n_spots": int(sum(len(v) for v in labs.values())), "n": int(sum(v["n"] for v in per.values())),
            "left_out_by_annotation": dict(sorted(left.items(), key=lambda kv: -kv[1])),
            "counts_per_patient": counts, "subtype_per_patient": subtype, "split_patients": split, "split": per,
            "split_rule": "train: the two patients with the most labelled spots; dev: of the others, the largest "
                          "with all three classes; test: the rest",
            "genes_per_patient": {p: len(g) for p, g in genes.items()}, "n_genes": len(feats),
            "detected_genes_p10_median_p90": np.percentile(detected, [10, 50, 90]).astype(int).tolist(),
            "detected_genes_over": "training spots only",
            "preprocessing": "x = ln(1 + 1e4 * count / total UMI count of the spot over all genes of its own count "
                             "matrix), then the genes shared by all six matrices; float32, sparse CSR",
            "not_inputs": ["H&E images", "spot coordinates", "clinical subtype", "nCount_RNA", "nFeature_RNA"],
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}, "seed": SEED}


PREPARE = {"SPA-04": prepare_breast_histology_compartment}
