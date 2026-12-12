"""GEN-01: is a human gene haploinsufficient (ClinGen), judged from its median expression in 54 adult tissues?

Labels: the ClinGen gene-dosage curations (CC0): `Sufficient Evidence for Haploinsufficiency` (score 3) -> 1,
`Dosage Sensitivity Unlikely for Haploinsufficiency` (score 40) -> 0; every other category is not an item.
Inputs: log1p of the GTEx v8 gene median TPM in each of the 54 tissues of the GCT file, standardized with the
training mean and standard deviation. A labelled gene is joined to GTEx through the HGNC complete set (HGNC id ->
Ensembl gene id); a gene without a GTEx row (GAB4, SHOX, SOX10) is not an item, and SIGLEC5 is left out because
its HGNC Ensembl id is an lncRNA in Ensembl 116, so it has no paralog family. 461 genes, 428 haploinsufficient.
The split sends whole paralog families to train, dev or test (`_paralogs`), shared with DEV-01.

ClinGen rewrites its download every day. The splits were built from the file of 2026-11-14 (sha256 d0cd11d3...);
a later file is read only for the genes labelled in that file (`SNAPSHOT_LABELLED`), and the label counts are
checked, so a later curation is never an item and a changed label stops the preparation.
"""
from __future__ import annotations

import csv
import gzip
import math
import re
import sys
from pathlib import Path

import numpy as np

from . import fetch, raw, sha256_file
from ._paralogs import (SPLIT_RULE, SPLITS, UNIT, hgnc_table, no_family_in_two_splits, shared_families,
                              split_census, train_only_matrix)

SOURCE = "haploinsufficiency"
CLASSES = ["dosage_sensitivity_unlikely", "haploinsufficient"]
CLINGEN_URL = "https://search.clinicalgenome.org/kb/gene-dosage/download"
CLINGEN_SNAPSHOT_SHA256 = "d0cd11d335b820cbb36735d192aba3114837a26590828492b1391cf0e9ebc4e0"
GTEX = "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
GTEX_URL = "https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/" + GTEX
GTEX_SHA256 = "ee7201ff2f280b0de5657d4b08e9a240362d9757efed7f7bd5dba35a5f8617b8"
HI = {"Sufficient Evidence for Haploinsufficiency": 1,
      "Dosage Sensitivity Unlikely for Haploinsufficiency": 0}
EXPECTED = {"rows": 462, "positive": 428, "negative": 34}        # labelled genes with a GTEx row
ITEMS = {"rows": 461, "positive": 428, "negative": 33}           # after EXCLUDED
# A labelled gene whose HGNC Ensembl id has no Compara gene tree in release 116, so its paralog family is unknown.
EXCLUDED = {"HGNC:10874": {"symbol": "SIGLEC5", "ensembl_gene_id": "ENSG00000105501", "label": 0,
                           "why": "Ensembl 116 annotates ENSG00000105501 as an lncRNA gene, so Compara builds no "
                                  "gene tree for it and its paralog family cannot be determined"}}
# HGNC ids (numbers) labelled 3 or 40 in the ClinGen file of 2026-11-14.
SNAPSHOT_LABELLED = frozenset(f"HGNC:{n}" for n in (
    45, 61, 175, 450, 493, 560, 583, 592, 603, 644, 649, 719, 795, 812, 869, 886, 897, 904, 939, 950, 952, 1071,
    1076, 1078, 1092, 1094, 1100, 1101, 1133, 1181, 1297, 1388, 1497, 1733, 1748, 1785, 1786, 1787, 1917, 1940,
    2023, 2092, 2193, 2197, 2200, 2201, 2207, 2209, 2348, 2488, 2509, 2514, 2553, 2555, 2557, 2567, 2578, 2584,
    2714, 2745, 2902, 2903, 2908, 2928, 2978, 3052, 3091, 3133, 3157, 3226, 3327, 3349, 3373, 3444, 3495, 3498,
    3512, 3513, 3519, 3522, 3546, 3551, 3581, 3583, 3603, 3663, 3666, 3688, 3700, 3748, 3754, 3756, 3770, 3775,
    3776, 3800, 3801, 3809, 3811, 3823, 4042, 4138, 4171, 4172, 4173, 4174, 4193, 4195, 4220, 4289, 4296, 4318,
    4319, 4392, 4451, 4585, 4586, 4680, 4837, 4921, 4979, 4982, 5024, 5044, 5048, 5136, 5157, 5284, 5389, 5465,
    5961, 5996, 6121, 6188, 6211, 6251, 6294, 6296, 6342, 6360, 6388, 6455, 6470, 6501, 6547, 6572, 6636, 6654,
    6769, 6770, 6833, 6913, 6990, 6996, 7001, 7010, 7095, 7105, 7127, 7132, 7133, 7325, 7329, 7370, 7391, 7448,
    7551, 7559, 7590, 7605, 7618, 7623, 7648, 7666, 7678, 7765, 7773, 7784, 7785, 7788, 7820, 7866, 7871, 7877,
    7881, 7960, 7975, 7979, 7981, 7983, 8008, 8079, 8082, 8108, 8148, 8495, 8512, 8522, 8574, 8592, 8609, 8616,
    8617, 8620, 8623, 8632, 8706, 8806, 8918, 9005, 9008, 9009, 9024, 9086, 9118, 9122, 9143, 9217, 9220, 9330,
    9388, 9411, 9462, 9585, 9588, 9607, 9608, 9644, 9701, 9799, 9811, 9820, 9823, 9834, 9871, 9884, 9967, 9984,
    10259, 10274, 10360, 10397, 10402, 10411, 10414, 10432, 10457, 10471, 10585, 10588, 10593, 10681, 10682, 10683,
    10760, 10771, 10780, 10808, 10820, 10848, 10853, 10874, 10889, 10923, 11005, 11022, 11042, 11055, 11079, 11100,
    11103, 11109, 11110, 11111, 11114, 11123, 11183, 11190, 11191, 11195, 11201, 11204, 11233, 11244, 11273, 11311,
    11354, 11355, 11389, 11405, 11411, 11425, 11444, 11494, 11497, 11590, 11600, 11602, 11603, 11604, 11621, 11623,
    11630, 11631, 11634, 11654, 11727, 11743, 11772, 11776, 11817, 11935, 11957, 11998, 12303, 12306, 12340, 12362,
    12363, 12428, 12496, 12570, 12630, 12632, 12637, 12687, 12731, 12766, 12796, 12810, 12873, 12874, 13013, 13030,
    13176, 13221, 13315, 13398, 13723, 13726, 13875, 14118, 14124, 14214, 14234, 14255, 14262, 14270, 14294, 14295,
    14373, 14561, 14598, 14881, 15573, 15673, 15766, 15840, 15924, 16466, 16499, 16627, 16639, 16695, 16768, 16783,
    16918, 16966, 16974, 17042, 17098, 17118, 17199, 17327, 17342, 17450, 17575, 17582, 17652, 18037, 18040, 18060,
    18145, 18318, 18325, 18332, 18420, 18423, 18475, 18527, 18541, 18618, 18674, 18685, 18801, 18806, 18827, 19087,
    19088, 19353, 19701, 20001, 20153, 20249, 20422, 20439, 20444, 20473, 20626, 20627, 20672, 20751, 20816, 20893,
    21042, 21082, 21208, 21316, 21637, 21684, 22962, 23068, 23575, 24156, 24283, 24565, 24650, 24713, 24931, 25230,
    25566, 25662, 26034, 26038, 26115, 26144, 26392, 26441, 26674, 26864, 26881, 27310, 28622, 28862, 28880, 28887,
    28912, 29010, 29012, 29059, 29187, 29190, 29217, 29259, 29357, 29433, 29529, 29834, 29861, 30500, 30720, 30778,
    30782, 30858, 30939
))

# The 54 tissues of the GCT header, in its order.
TISSUES: tuple[str, ...] = (
    "Adipose - Subcutaneous", "Adipose - Visceral (Omentum)", "Adrenal Gland", "Artery - Aorta",
    "Artery - Coronary", "Artery - Tibial", "Bladder", "Brain - Amygdala",
    "Brain - Anterior cingulate cortex (BA24)", "Brain - Caudate (basal ganglia)",
    "Brain - Cerebellar Hemisphere", "Brain - Cerebellum", "Brain - Cortex", "Brain - Frontal Cortex (BA9)",
    "Brain - Hippocampus", "Brain - Hypothalamus", "Brain - Nucleus accumbens (basal ganglia)",
    "Brain - Putamen (basal ganglia)", "Brain - Spinal cord (cervical c-1)", "Brain - Substantia nigra",
    "Breast - Mammary Tissue", "Cells - Cultured fibroblasts", "Cells - EBV-transformed lymphocytes",
    "Cervix - Ectocervix", "Cervix - Endocervix", "Colon - Sigmoid", "Colon - Transverse",
    "Esophagus - Gastroesophageal Junction", "Esophagus - Mucosa", "Esophagus - Muscularis", "Fallopian Tube",
    "Heart - Atrial Appendage", "Heart - Left Ventricle", "Kidney - Cortex", "Kidney - Medulla", "Liver", "Lung",
    "Minor Salivary Gland", "Muscle - Skeletal", "Nerve - Tibial", "Ovary", "Pancreas", "Pituitary", "Prostate",
    "Skin - Not Sun Exposed (Suprapubic)", "Skin - Sun Exposed (Lower leg)", "Small Intestine - Terminal Ileum",
    "Spleen", "Stomach", "Testis", "Thyroid", "Uterus", "Vagina", "Whole Blood",
)


def _slug(tissue: str) -> str:
    return "log1p_tpm_" + re.sub(r"[^a-z0-9]+", "_", tissue.lower()).strip("_")


FEATURES: tuple[str, ...] = tuple(_slug(t) for t in TISSUES)
TISSUE_OF = dict(zip(FEATURES, TISSUES))


_NOTED: set = set()


def clingen_file() -> Path:
    path = fetch(CLINGEN_URL, raw(SOURCE, "clingen.csv"))
    if path not in _NOTED and sha256_file(path) != CLINGEN_SNAPSHOT_SHA256:
        _NOTED.add(path)
        print(f"{path}: a later ClinGen file than the one the published splits were built from; only the genes "
              f"labelled in that file are read", file=sys.stderr)
    return path


def clingen_rows(path: Path) -> list[dict]:
    """The gene rows under the CSV's gene-level header, each with `label` (1, 0 or None)."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    headers = [i for i, row in enumerate(rows) if row[:3] == ["GENE SYMBOL", "HGNC ID", "HAPLOINSUFFICIENCY"]]
    if len(headers) != 1:
        raise ValueError("expected one ClinGen gene-level header")
    head = rows[headers[0]]
    out = [dict(zip(head, r)) for r in rows[headers[0] + 1:] if r and r[0] and not r[0].startswith("+")]
    ids = [r["HGNC ID"] for r in out]
    if len(set(ids)) != len(ids) or not all(x.startswith("HGNC:") for x in ids):
        raise ValueError("duplicate or invalid HGNC identifier")
    for r in out:
        r["label"] = HI.get(r["HAPLOINSUFFICIENCY"])
    return out


def gtex_rows(path: Path) -> tuple[list[str], dict[str, dict]]:
    """(tissues, {version-less Ensembl id: {tissue: median TPM}}); pseudoautosomal X/Y genes are left out."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        if stream.readline().strip() != "#1.2":
            raise ValueError("expected GCT v1.2")
        nrows, ncols = map(int, stream.readline().split())
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames or reader.fieldnames[:2] != ["Name", "Description"]:
            raise ValueError("unexpected GTEx columns")
        tissues = reader.fieldnames[2:]
        out, par_y, parsed = {}, set(), 0
        for r in reader:
            parsed += 1
            gene = r["Name"].split(".")[0]
            if r["Name"].endswith("_PAR_Y"):      # both copies of a pseudoautosomal gene are left out
                par_y.add(gene)
                continue
            if gene in out:
                raise ValueError("ambiguous GTEx version-stripped gene ID")
            values = {t: float(r[t]) for t in tissues}
            if any(not math.isfinite(v) or v < 0 for v in values.values()):
                raise ValueError("invalid median TPM")
            out[gene] = values
    if parsed != nrows or len(tissues) != ncols:
        raise ValueError("GCT dimensions disagree with parsed table")
    for gene in par_y:
        out.pop(gene, None)
    return tissues, out


def constraint_free_candidates() -> tuple[list[str], list[dict], list[str]]:
    """(tissues, labelled genes with a GTEx row in ClinGen order, symbols of labelled genes without one)."""
    genes = {r["hgnc_id"]: r for r in hgnc_table()}
    tissues, expression = gtex_rows(fetch(GTEX_URL, raw(SOURCE, GTEX), GTEX_SHA256))
    rows, missing = [], []
    for r in clingen_rows(clingen_file()):
        if r["label"] is None or r["HGNC ID"] not in SNAPSHOT_LABELLED:
            continue
        gene = genes.get(r["HGNC ID"], {}).get("ensembl_gene_id")
        if gene not in expression:
            missing.append(r["GENE SYMBOL"])
            continue
        rows.append({"hgnc_id": r["HGNC ID"], "ensembl_gene_id": gene, "symbol": r["GENE SYMBOL"],
                     "label": r["label"], **expression[gene]})
    return tissues, rows, missing


def candidates() -> tuple[list[str], list[dict]]:
    """(the tissue header, this task's items), with the label counts, the exclusion and the header checked."""
    tissues, rows, missing = constraint_free_candidates()
    got = {"rows": len(rows), "positive": sum(r["label"] == 1 for r in rows),
           "negative": sum(r["label"] == 0 for r in rows)}
    if got != EXPECTED:
        raise ValueError(f"GEN-01: the ClinGen and GTEx join gives {got}, not {EXPECTED}: ClinGen changed a label "
                         f"of a gene since 2026-11-14; the published splits need that file "
                         f"(sha256 {CLINGEN_SNAPSHOT_SHA256}) at {raw(SOURCE, 'clingen.csv')}")
    held = {r["hgnc_id"]: r for r in rows if r["hgnc_id"] in EXCLUDED}
    if set(held) != set(EXCLUDED) or any((r["ensembl_gene_id"], r["label"]) != (EXCLUDED[h]["ensembl_gene_id"],
                                                                              EXCLUDED[h]["label"])
                                         for h, r in held.items()):
        raise ValueError("GEN-01: the excluded gene is no longer the candidate it was")
    rows = [r for r in rows if r["hgnc_id"] not in EXCLUDED]
    items = {"rows": len(rows), "positive": sum(r["label"] == 1 for r in rows),
             "negative": sum(r["label"] == 0 for r in rows)}
    if items != ITEMS:
        raise ValueError(f"GEN-01: the items are {items}, not {ITEMS}")
    if tuple(tissues) != TISSUES:
        raise ValueError("GEN-01: the GTEx header is not the 54-tissue panel")
    if sorted(missing) != ["GAB4", "SHOX", "SOX10"]:
        raise ValueError(f"GEN-01: the labelled genes without a GTEx row changed: {sorted(missing)}")
    if len({r["ensembl_gene_id"] for r in rows}) != len(rows):
        raise ValueError("a gene appears twice in the GEN-01 candidates")
    return list(tissues), rows


def prepare_gene_haploinsufficiency(out: Path) -> dict:
    tissues, rows = candidates()
    table, closure = shared_families()
    genes = [r["ensembl_gene_id"] for r in rows]
    missing_family = [g for g in genes if g not in table]
    if missing_family:
        raise ValueError(f"GEN-01: genes without a paralog family: {missing_family[:5]}")
    units = np.array([table[g][0] for g in genes])
    splits = np.array([table[g][1] for g in genes])
    y = np.array([r["label"] for r in rows], dtype=np.int64)
    is_train = splits == "train"
    source_units = np.array([[float(r[t]) for t in tissues] for r in rows], dtype=np.float64)
    if not np.isfinite(source_units).all() or (source_units < 0).any():
        raise ValueError("GEN-01: a median TPM is missing or negative")
    panel = np.log1p(source_units)
    Z, info = train_only_matrix(panel, is_train, list(FEATURES), splits)
    if any(v["missing_total"] for v in info.values()):
        raise ValueError("GEN-01: this panel must have no missing cell")
    X = Z.astype(np.float32)

    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        take = splits == split
        if not take.any():
            raise ValueError(f"GEN-01: the family split left {split} empty")
        np.savez_compressed(out / f"{split}.npz", X=X[take], y=y[take], unit=units[take],
                            gene=np.array(genes)[take])
    (out / "features.txt").write_text("\n".join(FEATURES) + "\n")
    no_family_in_two_splits(units, splits)

    stats = {}
    for j, f in enumerate(FEATURES):
        column = source_units[:, j]
        stats[f] = dict(info[f], tissue=TISSUE_OF[f],
                        train_median_source_units=float(np.median(column[is_train])),
                        train_p10_p90_source_units=[float(np.percentile(column[is_train], q)) for q in (10, 90)],
                        train_share_above_1_tpm=float(np.mean(column[is_train] >= 1.0)))
    return {
        "task": "gene_haploinsufficiency", "id": "GEN-01", "classes": CLASSES,
        "what": "adult tissue median expression -> ClinGen haploinsufficiency sufficient evidence (1) against dosage "
                "sensitivity unlikely (0); one item is one gene, one independent unit is one paralog family",
        "label": {"rule": "the ClinGen haploinsufficiency category: 'Sufficient Evidence for Haploinsufficiency' "
                          "-> 1, 'Dosage Sensitivity Unlikely for Haploinsufficiency' -> 0",
                  "negative_is": "a gene ClinGen curated as dosage-sensitivity-unlikely (score 40), largely on "
                                 "observed population loss-of-function evidence; not proof of no phenotype",
                  "excluded": "unlabelled rows (no, little or emerging evidence, autosomal-recessive phenotype), "
                              "the labelled genes without a GTEx row (GAB4, SHOX, SOX10), and SIGLEC5 (no paralog "
                              "family in Ensembl 116)"},
        "features": list(FEATURES), "n_features": len(FEATURES),
        "feature_definition": {f: {"source_column": TISSUE_OF[f], "transform": "log1p of the median TPM",
                                   "what": f"log1p of the GTEx v8 median expression of this gene in {TISSUE_OF[f]}, "
                                           f"TPM", "larger_means": f"more expressed in {TISSUE_OF[f]}"}
                               for f in FEATURES},
        "never_inputs": ["the label and the ClinGen category, evidence text and disease associations",
                         "gnomAD pLI, LOEUF and every other population-constraint metric",
                         "every published or predicted haploinsufficiency score",
                         "the gene's identifiers (HGNC, Ensembl, symbol)", "the paralog family id and the split"],
        "split": {s: split_census(units, y, splits, s) for s in SPLITS}, "split_rule": SPLIT_RULE,
        "unit": "paralog_family", "unit_definition": UNIT,
        "missing_rule": "no cell is missing: GTEx reports a median TPM for every tissue of a retained gene",
        "preprocessing": "GTEx median TPM -> log1p -> standardization with the training mean and standard deviation",
        "excluded_genes": EXCLUDED,
        "source": {"labels": {"name": "ClinGen gene-dosage curations (CC0), file of 2026-11-14",
                              "url": CLINGEN_URL, "sha256": CLINGEN_SNAPSHOT_SHA256,
                              "file_read_sha256": sha256_file(raw(SOURCE, "clingen.csv"))},
                   "expression": {"name": "GTEx v8 gene median TPM per tissue", "url": GTEX_URL,
                                  "sha256": GTEX_SHA256},
                   "paralog_families": {"service": "Ensembl REST, Compara release 116",
                                        "genes": closure["genes"], "families": closure["families"],
                                        "gene_groups_sha256": closure["gene_groups_sha256"]}},
        "feature_train_stats": stats,
        "feature_train_p01_p50_p99": {f: stats[f]["train_p01_p50_p99"] for f in FEATURES},
    }


PREPARE = {"GEN-01": prepare_gene_haploinsufficiency}
