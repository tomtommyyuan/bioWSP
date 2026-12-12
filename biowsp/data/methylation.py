"""DNA methylation: EPI-01 (age) and EPI-02 (current smoking) from whole-blood 450K arrays; EPI-03 (cell lineage)
from the sorted-cell sequencing atlas of Loyfer et al. 2023.

EPI-01 and EPI-02 read one panel of 63 CpG sites (`PANEL`), fixed from published blood studies of smoking and of
age, checked against the array manifest only. The inputs are the depositors' processed beta values, unscaled; a
missing beta takes the training median of its site.
  EPI-01  GSE87571: recorded age. Test = the samples run on the arrays in 2013; the 2012 samples go to train or dev
          by a hash of the GSM id (70/30).
  EPI-02  GSE85210 (smokers / non-smokers): train, dev and source_test by a hash of the sample name (50/20/30).
          Test = GSE50660, current versus never smokers (former smokers left out).

EPI-03: GEO GSE186458 ships one `.beta` file per sample (methylated and total reads for each of the 29,401,795 CpGs
of UCSC hg38, in chromosome order, no coordinates). A feature is the pooled methylation of the CpGs within 500 bp
of the transcription start site of a gene enriched in one cell type of the Human Protein Atlas (release 24); the
panel takes up to three such genes per HPA cell type that have enough reads in 90% of all samples. The CpG index is
rebuilt from the sequence (the ENCODE analysis set, with the six chromosomes it hard-masks taken from UCSC) and
checked with one unmethylated housekeeping promoter per chromosome. Labels are eight lineages of the sorted cell
types; the unit is a donor proxy (laboratory, age, sex, race), split 50/20/30 by a hash.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import re
import zipfile
from pathlib import Path

import numpy as np

from . import fetch, raw
from ._genome import grch38_fasta, gencode_gtf, ucsc_chromosome

GEO = "https://ftp.ncbi.nlm.nih.gov/geo"
SOURCES = {  # file under $BIOWSP_RAW: (url, sha256)
    "epi/gpl13534/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz": (
        f"{GEO}/platforms/GPL13nnn/GPL13534/suppl/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz",
        "df3d5009d9b5b878507ba330bbcd7d2012455f6d0aa92c2df897f53a28452c33"),
    "epi/gse87571/GSE87571_matrix1of2.txt.gz": (
        f"{GEO}/series/GSE87nnn/GSE87571/suppl/GSE87571_matrix1of2.txt.gz",
        "bf657e5f22117c2b88e54def34723a7c8c121338b5185b9c9494b4733602909b"),
    "epi/gse87571/GSE87571_matrix2of2.txt.gz": (
        f"{GEO}/series/GSE87nnn/GSE87571/suppl/GSE87571_matrix2of2.txt.gz",
        "ac465847a7da32e2f362e9035a7cd6e915504e0a2dc266c45191897a0e8244c9"),
    "epi/gse87571/GSE87571_additional_sample_chararcteristics.xlsx": (
        f"{GEO}/series/GSE87nnn/GSE87571/suppl/GSE87571_additional_sample_chararcteristics.xlsx",
        "829e6c484feb44188d4bb9eaf682f95f1f86a87f94510ba41e1866c26d327d90"),
    "epi/gse87571/GSE87571_series_matrix.txt.gz": (
        f"{GEO}/series/GSE87nnn/GSE87571/matrix/GSE87571_series_matrix.txt.gz",
        "4409fe0068511d0b22e501145cefa2fd978fadd74fe2b1d68e64fa63fed84fe6"),
    "epi/gse85210/GSE85210_Matrix_processed.txt.gz": (
        f"{GEO}/series/GSE85nnn/GSE85210/suppl/GSE85210_Matrix_processed.txt.gz",
        "2a172258ff4214bd43fe117643366d9df2d217f76c88603895c60f760c508c5d"),
    "epi/gse85210/GSE85210_series_matrix.txt.gz": (
        f"{GEO}/series/GSE85nnn/GSE85210/matrix/GSE85210_series_matrix.txt.gz",
        "32083fc93b82527e19d09804185ca331befda4652ce3b57c5adcc11b665981b7"),
    "epi/gse50660/GSE50660_series_matrix.txt.gz": (
        f"{GEO}/series/GSE50nnn/GSE50660/matrix/GSE50660_series_matrix.txt.gz",
        "e8a2829b566f2a2cf7249252a1daf7b22d6a913fa2861996c343551e31fed2dc"),
    "epi/gse186458/GSE186458_family.soft.gz": (
        f"{GEO}/series/GSE186nnn/GSE186458/soft/GSE186458_family.soft.gz",
        "2a698d24bed062e09e99dc4189520f1cf402e1b4f61eb69c77e446ddfe0783bf"),
    "epi/hpa_v24/proteinatlas.tsv.zip": (
        "https://v24.proteinatlas.org/download/proteinatlas.tsv.zip",
        "c987537be83a539a24936f2a2f0b7592402b6a4632e10fda3ca495b24c049cf4"),
}
MANIFEST = "epi/gpl13534/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz"
PANEL = """cg05575921 cg21161138 cg26703534 cg25648203 cg14817490 cg03991871 cg23576855 cg03636183 cg21566642 cg01940273
cg05951221 cg06126421 cg15342087 cg24859433 cg09935388 cg12876356 cg18146737 cg18316974 cg19859270 cg12803068 cg22132788
cg25949550 cg21322436 cg19572487 cg11660018 cg21611682 cg02657160 cg23161492 cg26271591 cg27241845 cg03329539 cg04885881
cg11231349 cg16867657 cg21572722 cg24724428 cg06639320 cg22454769 cg14361627 cg08097417 cg07553761 cg04875128 cg19283806
cg10501210 cg02228185 cg25809905 cg17861230 cg09809672 cg04208403 cg00481951 cg25478614 cg06784991 cg22736354 cg23606718
cg07547549 cg18473521 cg01528542 cg23500537 cg02650266 cg08234504 cg20822990 cg07955995 cg21296230""".split()
SEED = 0


def _source(name: str) -> Path:
    url, sha = SOURCES[name]
    return fetch(url, raw(name), sha)


def _files(*names: str) -> dict:
    return {n: SOURCES[n][1] for n in names}


def _hash01(key: str, seed: int = SEED) -> float:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16) / 2 ** 64


# ------------------------------------------------------------------------------------------------ 450K panel
def panel_annotation() -> list[dict]:
    """The panel in genomic order with the manifest's annotation of each site (hg19)."""
    rows = {}
    with gzip.open(_source(MANIFEST), "rt", encoding="utf-8") as f:
        r = csv.reader(f)
        for row in r:
            if row and row[0] == "IlmnID":
                col = {c: i for i, c in enumerate(row)}
                break
        uniq = lambda s: ";".join(sorted({g for g in s.split(";") if g}))  # noqa: E731
        for row in r:
            if row and row[0] in PANEL:
                rows[row[0]] = {"id": row[0], "chr": row[col["CHR"]], "pos_hg19": int(row[col["MAPINFO"]]),
                                "gene": uniq(row[col["UCSC_RefGene_Name"]]), "gene_region": uniq(row[col["UCSC_RefGene_Group"]]),
                                "cpg_island": row[col["Relation_to_UCSC_CpG_Island"]]}
    assert len(rows) == len(PANEL) == 63, f"{len(rows)} of {len(PANEL)} panel sites are in the manifest"
    return sorted(rows.values(), key=lambda v: (int(v["chr"]), v["pos_hg19"]))


def _panel_rows(src: str, name: str, header_lines: int = 0, header_id: bytes | None = None) -> Path:
    """The panel's rows of a processed beta matrix, with its header, as tab-separated text (cached under
    $BIOWSP_RAW/epi/panel63/). Quotes are removed from every line; a line is kept when it is one of the first
    `header_lines`, when its first field is `header_id`, or when its first field is a panel site."""
    dest = raw("epi", "panel63", name)
    if dest.exists():
        return dest
    ids = {cg.encode() for cg in PANEL}
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(name + ".part")
    with gzip.open(_source(src), "rb") as f, open(part, "wb") as o:
        for n, line in enumerate(f, 1):
            line = line.replace(b'"', b"")
            body = line[:-1] if line.endswith(b"\n") else line
            first = body.split(b"\t", 1)[0]
            if n <= header_lines or (header_id is not None and first == header_id) or first in ids:
                o.write(body + b"\n")
    part.rename(dest)
    return dest


def _series(path) -> dict:
    """The sample rows of a GEO series matrix: accession, title and the characteristics by their key."""
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                k, *v = line.rstrip("\n").split("\t")
                rows.setdefault(k, []).append([x.strip('"') for x in v])
    out = {"gsm": rows["!Sample_geo_accession"][0], "title": rows["!Sample_title"][0]}
    for r in rows.get("!Sample_characteristics_ch1", []):
        key = r[0].split(":")[0].strip()
        out[key] = [x.split(":", 1)[1].strip() if ":" in x else "" for x in r]
    return out


def _matrix(path, order: list[str], header_lines: int = 1) -> tuple[list[str], np.ndarray]:
    """(column names, betas (63, n)) of an extracted panel file, rows put in the panel's order."""
    lines = path.read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    for extra in lines[1:header_lines]:          # GSE85210's header is broken over two lines in the deposit
        head += extra.split("\t")[1:]
    rows = {r[0]: r[1:] for r in (ln.split("\t") for ln in lines[header_lines:])}
    assert all(len(v) == len(head) - 1 for v in rows.values()), f"{path.name}: ragged rows"
    num = lambda v: float(v) if v not in ("", "NA", "null") else np.nan  # noqa: E731
    return head[1:], np.array([[num(v) for v in rows[cg]] for cg in order])


def _save(out: Path, split: str, X, y, ids) -> None:
    np.savez_compressed(out / f"{split}.npz", X=X, y=y, sample=np.asarray(ids))


def _fill(Xs: dict) -> tuple[dict, dict]:
    """Missing betas take the training median of their site; the count per split is reported."""
    med = np.nanmedian(Xs["train"], axis=0)
    n_missing = {s: int(np.isnan(X).sum()) for s, X in Xs.items()}
    return {s: np.where(np.isnan(X), med, X) for s, X in Xs.items()}, n_missing


def _meta(out: Path, task: str, ann: list[dict], Xtr: np.ndarray, extra: dict) -> dict:
    (out / "features.txt").write_text("\n".join(a["id"] for a in ann) + "\n")
    return {"task": task, "features": [a["id"] for a in ann], "n_features": len(ann), "panel": ann,
            "feature_train_p01_p50_p99": {a["id"]: [float(np.percentile(Xtr[:, i], q)) for q in (1, 50, 99)]
                                          for i, a in enumerate(ann)},
            "panel_provenance": "fixed from the published literature on smoking and on age in blood; verified "
                                "against the array manifest only (63 of 64 candidates present)",
            "array": "Illumina HumanMethylation450 (GPL13534); beta values as processed by each depositor",
            "seed": SEED, "versions": {"numpy": np.__version__}, **extra}


def prepare_blood_chronological_age(out: Path) -> dict:
    import pandas as pd

    ann = panel_annotation()
    order = [a["id"] for a in ann]
    s = _series(_source("epi/gse87571/GSE87571_series_matrix.txt.gz"))
    xname = {t.split()[0]: g for t, g in zip(s["title"], s["gsm"])}             # "X12 genomic DNA ..." -> GSM
    cols, betas = [], []
    for part in (1, 2):
        path = _panel_rows(f"epi/gse87571/GSE87571_matrix{part}of2.txt.gz", f"gse87571_part{part}.tsv", header_lines=1)
        c, b = _matrix(path, order)
        keep = [i for i, n in enumerate(c) if not n.endswith(".1")]             # "X12.1" is X12's detection p-value
        cols += [c[i] for i in keep]
        betas.append(b[:, keep])
    X = np.concatenate(betas, axis=1).T                                         # (samples, 63)
    gsm = [xname[c] for c in cols]
    age = pd.to_numeric(pd.Series(s["age"], index=s["gsm"]), errors="coerce").reindex(gsm).to_numpy()
    sheet_raw = pd.read_excel(_source("epi/gse87571/GSE87571_additional_sample_chararcteristics.xlsx"), header=None)
    hrow = next(i for i in range(6) if str(sheet_raw.iloc[i, 0]).strip().lower() == "geo accession")
    sheet = sheet_raw.iloc[hrow + 1:].copy()
    sheet.columns = [str(c).replace("characteristics: ", "") for c in sheet_raw.iloc[hrow]]
    batch = sheet.set_index("geo accession")["Sample_Group"].reindex(gsm).astype(int).to_numpy()
    ok = ~np.isnan(age)
    u = np.array([_hash01(g) for g in gsm])
    split = np.where(batch == 2013, "test", np.where(u < 0.70, "train", "dev"))
    Xs, n_missing = _fill({sp: X[ok & (split == sp)] for sp in ("train", "dev", "test")})
    per = {}
    for sp in ("train", "dev", "test"):
        k = ok & (split == sp)
        _save(out, sp, Xs[sp], age[k].astype(np.float64), np.array(gsm)[k])
        a = age[k]
        per[sp] = {"n": int(k.sum()), "units": int(k.sum()), "age_mean": float(a.mean()), "age_sd": float(a.std(ddof=1)),
                   "age_median": float(np.median(a)), "age_min": float(a.min()), "age_max": float(a.max()),
                   "missing_betas_filled": n_missing[sp]}
    return _meta(out, "blood_chronological_age", ann, Xs["train"], {
        "source": {"name": "GEO GSE87571, \"Continuous Aging of the Human DNA Methylome Throughout the Human "
                           "Lifespan\" (PMID 23826282): whole blood, 732 samples on the Illumina 450K array, the "
                           "depositors' processed matrices",
                   "files": _files("epi/gse87571/GSE87571_series_matrix.txt.gz",
                                   "epi/gse87571/GSE87571_additional_sample_chararcteristics.xlsx",
                                   "epi/gse87571/GSE87571_matrix1of2.txt.gz", "epi/gse87571/GSE87571_matrix2of2.txt.gz",
                                   MANIFEST)},
        "target": "recorded chronological age (years)",
        "n_samples": int(len(gsm)), "left_out": {"age not recorded": int((~ok).sum())}, "n": int(ok.sum()), "split": per,
        "split_rule": "test = the samples run on the arrays in 2013 (Sample_Group 2013); the samples run in 2012 go to "
                      "train or dev by u = first 8 bytes of sha256('0:' + GSM) / 2^64, train u < 0.70",
        "array_batches": {"2012": int((batch == 2012).sum()), "2013": int((batch == 2013).sum())},
        "independence": "one sample per GSM; the deposit carries no person or family identifier, and the cohort "
                        "includes relatives",
        "missing_fill": "the training median of the site"})


def prepare_blood_current_smoking(out: Path) -> dict:
    ann = panel_annotation()
    order = [a["id"] for a in ann]
    # source cohort GSE85210: smoker / non-smoker as deposited
    s = _series(_source("epi/gse85210/GSE85210_series_matrix.txt.gz"))
    status = {t.split()[-1]: st for t, st in zip(s["title"], s["subject status"])}   # "... of sample SE1218"
    cols, B = _matrix(_panel_rows("epi/gse85210/GSE85210_Matrix_processed.txt.gz", "gse85210.tsv", header_lines=2),
                      order, header_lines=2)
    keep = [i for i, n in enumerate(cols) if n != "Detection Pval"]
    name = [cols[i] for i in keep]
    Xs_src = B[:, keep].T
    assert set(status[n] for n in name) == {"smoker", "non-smoker"}
    y_src = np.array([int(status[n] == "smoker") for n in name])
    u = np.array([_hash01(n) for n in name])
    part = np.where(u < 0.50, "train", np.where(u < 0.70, "dev", "source_test"))
    # target cohort GSE50660: 0 never, 1 former, 2 current; former smokers are left out
    t = _series(_source("epi/gse50660/GSE50660_series_matrix.txt.gz"))
    key = next(k for k in t if k.startswith("smoking"))
    code = dict(zip(t["gsm"], t[key]))
    tcols, TB = _matrix(_panel_rows("epi/gse50660/GSE50660_series_matrix.txt.gz", "gse50660.tsv", header_id=b"ID_REF"),
                        order)
    keep_t = [i for i, g in enumerate(tcols) if code[g] in ("0", "2")]
    y_tgt = np.array([int(code[tcols[i]] == "2") for i in keep_t])
    X = {"train": Xs_src[part == "train"], "dev": Xs_src[part == "dev"], "source_test": Xs_src[part == "source_test"],
         "test": TB[:, keep_t].T}
    y = {"train": y_src[part == "train"], "dev": y_src[part == "dev"], "source_test": y_src[part == "source_test"],
         "test": y_tgt}
    ids = {sp: np.array(name)[part == sp] for sp in ("train", "dev", "source_test")} | {
        "test": np.array([tcols[i] for i in keep_t])}
    X, n_missing = _fill(X)
    per = {}
    for sp in X:
        _save(out, sp, X[sp], y[sp].astype(np.int64), ids[sp])
        per[sp] = {"n": int(len(y[sp])), "units": int(len(y[sp])), "positive": int(y[sp].sum()),
                   "cohort": "GSE50660" if sp == "test" else "GSE85210", "missing_betas_filled": n_missing[sp]}
    age = np.array([float(a) for a in t["age"]])
    sex = np.array(t["gender"])
    pick = np.array(keep_t)
    return _meta(out, "blood_current_smoking", ann, X["train"], {
        "source": {"name": "GEO GSE85210 (PMID 27935972; 172 smokers and 81 non-smokers, healthy unrelated "
                           "volunteers, whole blood) for train, dev and the held-out source test; GEO GSE50660 "
                           "(PMID 25424692; never, former and current smokers, peripheral blood) for the test",
                   "files": _files("epi/gse85210/GSE85210_series_matrix.txt.gz",
                                   "epi/gse85210/GSE85210_Matrix_processed.txt.gz",
                                   "epi/gse50660/GSE50660_series_matrix.txt.gz", MANIFEST)},
        "n": int(sum(len(v) for v in y.values())), "split": per,
        "labels": {"GSE85210": "subject status as deposited: smoker (1) / non-smoker (0); the deposit has no "
                               "former-smoker category, age or sex",
                   "GSE50660": "the deposit's code 2, current smoker (1) / 0, never smoker (0)"},
        "left_out": {"former smokers of GSE50660 (code 1)": int(sum(code[g] == "1" for g in tcols))},
        "split_rule": "GSE85210: u = first 8 bytes of sha256('0:' + sample name) / 2^64; train u < 0.50, dev u < 0.70, "
                      "source_test otherwise. GSE50660 (current and never smokers) is the test split, whole.",
        "test_cohort_covariates": {"age_mean_current": float(age[pick][y_tgt == 1].mean()),
                                   "age_mean_never": float(age[pick][y_tgt == 0].mean()),
                                   "male_share_current": float((sex[pick][y_tgt == 1] == "Male").mean()),
                                   "male_share_never": float((sex[pick][y_tgt == 0] == "Male").mean())},
        "missing_fill": "the training median of the site"})


# ------------------------------------------------------------------------------------------------ EPI-03 atlas
CHROMS = tuple(f"chr{i}" for i in range(1, 23)) + ("chrX", "chrY", "chrM")      # the order of the .beta index
MASKED_IN_THE_ANALYSIS_SET = ("chr5", "chr14", "chr19", "chr21", "chr22", "chrY")
N_CPG = 29_401_795
CHECK_FLANK, UNMETHYLATED = 150, 0.15
PER_CELL_TYPE, CANDIDATES, FLANK, MIN_CPG, MIN_READS, COVERED = 3, 10, 500, 5, 10, 0.9
COVERAGE_QC = ("Transductive full-cohort read-depth QC: candidate coverage is checked across train, dev and test "
               "before splitting. No target label or methylation fraction enters this coverage filter.")
# One constitutively expressed gene with a CpG-island promoter per chromosome the panel reads (on X, a gene that
# escapes X inactivation, so that its promoter is unmethylated on both copies in women too).
HOUSEKEEPING = ("RPL11", "RPS7", "RPL32", "RPL34", "RPS23", "EEF1A1", "ACTB", "RPL8", "RPL35", "RPS24", "RPS13",
                "GAPDH", "RPL21", "RPS29", "RPS17", "RPS2", "POLR2A", "RPL17", "EEF2", "RPS21", "SOD1", "RPL3",
                "EIF1AX")
CLASSES = ["epithelial", "endothelial", "lymphoid", "myeloid", "mesenchymal", "neural", "endocrine",
           "striated_muscle"]
CLASS_DESC = {
    "epithelial": "epithelium of any organ, with hepatocytes, pancreatic acinar and duct cells, podocytes and "
                  "keratinocytes",
    "endothelial": "vascular endothelium of any organ",
    "lymphoid": "B cells, T-cell subsets and NK cells",
    "myeloid": "granulocytes, monocytes, tissue macrophages and erythrocyte progenitors",
    "mesenchymal": "fibroblasts, smooth muscle, adipocytes and osteoblasts",
    "neural": "neurons and oligodendrocytes",
    "endocrine": "pancreatic islet alpha, beta and delta cells and enteroendocrine cells of the gut",
    "striated_muscle": "cardiomyocytes and skeletal muscle",
}
# Every sorted cell type the deposit names -> its lineage; an unlisted value stops the preparation.
LINEAGE = {
    "Epithelium": "epithelial", "Basal epithelial": "epithelial", "Luminal epithelial": "epithelial",
    "keratinocyte": "epithelial", "Podocyte": "epithelial", "Hepatocyte": "epithelial", "Acinar": "epithelial",
    "Duct": "epithelial",
    "Endothelium": "endothelial",
    "B cells": "lymphoid", "Memory B cells": "lymphoid", "NK": "lymphoid", "T (CD3+) cells": "lymphoid",
    "T helper(CD4+) cells": "lymphoid", "T cytotoxic (CD8+) cells": "lymphoid", "T central memory CD4": "lymphoid",
    "T effector memory CD4": "lymphoid", "T effector cell CD8": "lymphoid", "T effector memory CD8": "lymphoid",
    "Naive T cells CD4": "lymphoid", "Naive T cells CD8": "lymphoid",
    "Granulocytes": "myeloid", "Monocytes": "myeloid", "Macrophages": "myeloid", "Erythrocyte progenitors": "myeloid",
    "Fibroblast": "mesenchymal", "Smooth muscle": "mesenchymal", "Adipocytes": "mesenchymal",
    "Osteoblasts": "mesenchymal",
    "Neuronal": "neural", "Oligodendrocytes": "neural",
    "Alpha": "endocrine", "Beta": "endocrine", "Delta": "endocrine", "Endocrine": "endocrine",
    "Cardiomyocyte": "striated_muscle", "Striated muscle": "striated_muscle",
}


def _beta_files() -> dict:
    """GSM id -> the sample's hg38 .beta file (all 207 sorted-cell samples, about 12 GB)."""
    out = {}
    for line in BETA_FILES.split("\n"):
        if line:
            sha, name = line.split()
            gsm = name.split("_")[0]
            url = f"{GEO}/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}"
            out[gsm] = fetch(url, raw("epi", "gse186458", "beta_hg38", name), sha)
    return out


def _samples(files: dict) -> tuple[list[dict], int]:
    """The deposit's sample sheet, one dict per sample that has a beta file, keyed by the characteristic's name."""
    out, cur = {}, None
    with gzip.open(_source("epi/gse186458/GSE186458_family.soft.gz"), "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("^"):
                cur = line.split("=")[1].strip() if line.startswith("^SAMPLE") else None
                if cur:
                    out[cur] = {"gsm": cur}
            elif cur and line.startswith("!Sample_characteristics_ch1 = ") and ":" in line:
                k, v = line.split(" = ", 1)[1].split(":", 1)
                out[cur][k.strip().lower()] = v.strip()
            elif cur and line.startswith("!Sample_title = "):
                out[cur]["title"] = line.split(" = ", 1)[1]
    rows = [dict(s, file=files[g]) for g, s in out.items() if g in files]
    assert len(rows) == len(files), "a beta file has no row in the sample sheet"
    return rows, len(out)


def _tss(gtf: Path) -> dict:
    """Ensembl gene id (no version) -> (name, chromosome, strand, TSS of the canonical transcript, 1-based)."""
    out = {}
    rx = {k: re.compile(k + r' "([^"]+)"') for k in ("gene_id", "gene_name")}
    with gzip.open(gtf, "rt", encoding="utf-8") as f:
        for line in f:
            if line[0] == "#":
                continue
            c = line.split("\t", 9)
            if c[2] != "transcript" or 'tag "Ensembl_canonical"' not in c[8]:
                continue
            gid = rx["gene_id"].search(c[8]).group(1).split(".")[0]
            out[gid] = (rx["gene_name"].search(c[8]).group(1), c[0], c[6], int(c[3]) if c[6] == "+" else int(c[4]))
    return out


def _candidates(tss: dict, cpg: dict, hpa: Path):
    """HPA's most specific genes of every cell type it lists, in rank order, each with a promoter that has CpGs.

    Up to `CANDIDATES` per cell type: the panel is the first `PER_CELL_TYPE` of them that the files actually cover,
    which is a condition on read depth and on nothing else.
    """
    import pandas as pd

    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(hpa).read("proteinatlas.tsv")), sep="\t", low_memory=False)
    e = d[d["RNA single cell type specificity"] == "Cell type enriched"].copy()
    e["cell_type"] = e["RNA single cell type specific nTPM"].str.split(":").str[0].str.strip()
    e["ntpm"] = e["RNA single cell type specific nTPM"].str.split(":").str[1].astype(float)
    e = e.sort_values(["cell_type", "RNA single cell type specificity score", "ntpm", "Gene"],
                      ascending=[True, False, False, True])
    out, seen = [], set()
    skipped = {"no canonical transcript on chr1-22 or X": 0, f"fewer than {MIN_CPG} CpGs at the promoter": 0}
    for cell_type, g in e.groupby("cell_type", sort=True):
        n = 0
        for gene, ens, score in zip(g.Gene, g.Ensembl, g["RNA single cell type specificity score"]):
            if n == CANDIDATES:
                break
            t = tss.get(ens)
            if t is None or t[1] not in CHROMS[:23]:
                skipped["no canonical transcript on chr1-22 or X"] += 1
                continue
            name, chrom, strand, pos = t
            lo, hi = np.searchsorted(cpg[chrom], [pos - 1 - FLANK, pos - 1 + FLANK + 1])
            if hi - lo < MIN_CPG:
                skipped[f"fewer than {MIN_CPG} CpGs at the promoter"] += 1
                continue
            if name in seen:
                continue
            seen.add(name)
            out.append({"gene": name, "ensembl": ens, "hpa_cell_type": cell_type, "hpa_score": float(score),
                        "chrom": chrom, "strand": strand, "tss": int(pos), "n_cpg": int(hi - lo),
                        "index": [int(lo), int(hi)]})
            n += 1
    return out, skipped, {"genes_in_the_table": int(len(d)), "cell_type_enriched": int(len(e)),
                          "cell_types": int(e.cell_type.nunique())}


def _sequence(chrom: str, fa) -> np.ndarray:
    """One chromosome as bytes, upper case: unmasked from UCSC where the analysis set has replaced sequence by N."""
    if chrom in MASKED_IN_THE_ANALYSIS_SET:
        with gzip.open(ucsc_chromosome(chrom), "rb") as f:
            assert f.readline().strip() == b">" + chrom.encode()
            seq = f.read()
        return np.frombuffer(seq.replace(b"\n", b"").upper(), dtype=np.uint8)
    return np.frombuffer(str(fa[chrom][:]).upper().encode(), dtype=np.uint8)


def _cpg_index():
    """{chromosome: 0-based positions of every CG}, each chromosome's offset in the .beta index, and the total.

    The .beta files index every CG of UCSC hg38 on chr1..22, X, Y, M in that order. The ENCODE analysis set is the
    same assembly with the pseudo-autosomal regions of Y and duplicated centromeric arrays (chr5, 14, 19, 21, 22)
    replaced by N, so those six chromosomes are read unmasked from UCSC.
    """
    import pyfaidx

    fa = pyfaidx.Fasta(str(grch38_fasta()), as_raw=True)
    count = lambda s: np.flatnonzero((s[:-1] == ord("C")) & (s[1:] == ord("G"))).astype(np.int64)  # noqa: E731
    pos, offset, n = {}, {}, 0
    for chrom in CHROMS:
        p = count(_sequence(chrom, fa))
        pos[chrom], offset[chrom] = p, n
        n += len(p)
    return pos, offset, int(n)


def _read(path, ranges: np.ndarray) -> np.ndarray:
    """Mean methylation of each index range of one .beta file: methylated reads over reads, NaN under MIN_READS."""
    b = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 2)
    assert b.shape[0] == N_CPG, f"{path.name}: {b.shape[0]} CpGs"
    out = np.full(len(ranges), np.nan)
    for i, (lo, hi) in enumerate(ranges):
        m, t = int(b[lo:hi, 0].sum()), int(b[lo:hi, 1].sum())
        if t >= MIN_READS:
            out[i] = m / t
    return out


def prepare_methylation_tissue_origin(out: Path) -> dict:
    import pandas as pd

    rows, n_sheet = _samples(_beta_files())
    unlisted = sorted({r["cell type"] for r in rows} - set(LINEAGE))
    assert not unlisted, f"cell types with no lineage: {unlisted}"
    pos, offset, n_cpg = _cpg_index()
    assert n_cpg == N_CPG, f"the rebuilt index has {n_cpg:,} CpGs, every file {N_CPG:,}"
    tss = _tss(gencode_gtf())
    panel, skipped, hpa = _candidates(tss, pos, _source("epi/hpa_v24/proteinatlas.tsv.zip"))
    by_name = {v[0]: v for v in tss.values()}
    house, house_chrom = [], []
    for g in HOUSEKEEPING:                # label-blind check of the rebuilt index: the core of a CpG-island promoter
        _, chrom, _, p = by_name[g]
        lo, hi = np.searchsorted(pos[chrom], [p - 1 - CHECK_FLANK, p - 1 + CHECK_FLANK + 1])
        house.append((offset[chrom] + lo, offset[chrom] + hi))
        house_chrom.append(chrom)
    assert set(house_chrom) == set(CHROMS[:23]), f"no check gene on {sorted(set(CHROMS[:23]) - set(house_chrom))}"
    ranges = np.array([(offset[c["chrom"]] + c["index"][0], offset[c["chrom"]] + c["index"][1]) for c in panel]
                      + house)
    V = np.stack([_read(r["file"], ranges) for r in rows])
    hk = V[:, len(panel):]
    covered = np.isfinite(hk).mean(axis=0)
    q95 = np.array([np.nanpercentile(hk[:, j], 95) if covered[j] else np.nan for j in range(hk.shape[1])])
    check = {f"{g} ({c})": {"covered": round(float(cv), 3), "median": round(float(np.nanmedian(hk[:, j])), 4),
                            "q95": round(float(q95[j]), 4)}
             for j, (g, c, cv) in enumerate(zip(HOUSEKEEPING, house_chrom, covered))}
    bad = {k: v for k, v in check.items() if not (v["covered"] >= 0.9 and v["q95"] < UNMETHYLATED)}
    assert not bad, f"promoters that should read unmethylated do not, so the index is misplaced there: {bad}"
    # Transductive QC: all samples, including future dev/test, contribute read depth to this panel choice.
    depth_ok = np.isfinite(V[:, :len(panel)]).mean(axis=0) >= COVERED
    keep, taken = [], {}
    for j, c in enumerate(panel):
        if depth_ok[j] and taken.get(c["hpa_cell_type"], 0) < PER_CELL_TYPE:
            keep.append(j)
            taken[c["hpa_cell_type"]] = taken.get(c["hpa_cell_type"], 0) + 1
    skipped[f"covered in fewer than {int(COVERED * 100)}% of samples"] = int(
        sum(1 for j, c in enumerate(panel) if not depth_ok[j] and j < max(keep) + 1))
    short = sorted(ct for ct in {c["hpa_cell_type"] for c in panel} if taken.get(ct, 0) < PER_CELL_TYPE)
    X = V[:, keep]
    panel = [panel[j] for j in keep]

    df = pd.DataFrame(rows)
    df["y"] = [CLASSES.index(LINEAGE[c]) for c in df["cell type"]]
    df["unit"] = [f"{a}|{b}|{c}|{d}" for a, b, c, d in zip(df.lab, df.age, df.sex, df.race)]
    need = {"dev": 1, "test": 2}                                       # samples of every class a split has to hold

    def assign(seed):
        u = df.unit.map(lambda k: _hash01(k, seed))
        return np.where(u < 0.50, "train", np.where(u < 0.70, "dev", "test"))

    for seed in range(1000):          # the first seed that leaves every class in every split: labels only, no model
        part = assign(seed)
        if all((df.y[part == s].value_counts().reindex(range(len(CLASSES)), fill_value=0) >= n).all()
               for s, n in need.items()) and (df.y[part == "train"].value_counts().reindex(
                   range(len(CLASSES)), fill_value=0) >= 3).all():
            break
    else:
        raise AssertionError("no seed gives every class to every split")
    df["part"] = part
    mu = np.nanmean(X[part == "train"], axis=0)                        # a region under MIN_READS: the training mean
    assert np.isfinite(mu).all()
    missing = np.isnan(X)
    X = np.where(missing, mu, X)

    feats = [c["gene"] for c in panel]
    (out / "features.txt").write_text("\n".join(feats) + "\n")
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    per = {}
    for split in ("train", "dev", "test"):
        k = part == split
        sub = df[k]
        np.savez_compressed(out / f"{split}.npz", X=X[k].astype(np.float64), y=sub.y.to_numpy(np.int64),
                            group=sub.unit.to_numpy(str), sample=sub.gsm.to_numpy(str),
                            tissue=sub.tissue.to_numpy(str), cell_type=sub["cell type"].to_numpy(str),
                            imputed=missing[k])
        per[split] = {"n": int(k.sum()), "units": int(sub.unit.nunique()),
                      "counts": [int((sub.y == i).sum()) for i in range(len(CLASSES))],
                      "cell_types": int(sub["cell type"].nunique()), "tissues": int(sub.tissue.nunique()),
                      "imputed_values": int(missing[k].sum())}
    tr = X[part == "train"]
    return {"task": "methylation_tissue_origin",
            "source": {"name": "Loyfer et al. 2023 (Nature 613:355), GEO GSE186458: deep whole-genome bisulfite "
                               "sequencing of sorted primary human cells; the processed hg38 `.beta` file of every "
                               "sample that has one. The panel's source is the Human Protein Atlas release 24 "
                               "(proteinatlas.tsv), the promoters are from GENCODE basic 44 and the CpG index from "
                               "the ENCODE GRCh38 no-alt analysis set",
                       "files": _files("epi/gse186458/GSE186458_family.soft.gz", "epi/hpa_v24/proteinatlas.tsv.zip"),
                       "release": {"samples_with_a_beta_file": len(rows), "rows_in_the_sample_sheet": n_sheet,
                                   "the_publication_reports": "205 samples, 137 donors, 39 groups",
                                   "not_used": f"{n_sheet - len(rows)} rows without a beta file: plasma cell-free "
                                               f"DNA and matched white blood cells, which are not sorted tissue"}},
            "target": "the lineage of the sorted cells, from the deposit's `cell type` field through `LINEAGE`",
            "classes": CLASSES, "class_descriptions": CLASS_DESC,
            "lineage_of_each_cell_type": LINEAGE,
            "cell_types_per_class": {c: sorted({k for k, v in LINEAGE.items() if v == c}) for c in CLASSES},
            "no_inferred_labels": "the label is the recorded identity of the sorted cells, never a deconvolved "
                                  "fraction",
            "panel": {"rule": f"for every cell type of HPA's single-cell-type specificity, the {PER_CELL_TYPE} "
                              f"'Cell type enriched' genes with the highest specificity score (ties: higher nTPM, "
                              f"then name) that have a canonical transcript on chr1-22 or X, at least "
                              f"{MIN_CPG} CpGs within {FLANK} bp of its start, and at least {MIN_READS} reads "
                              f"there in {int(COVERED * 100)}% of the samples",
                      "candidate_provenance": "HPA's specificity ranks come from RNA expression in other samples; "
                                              "final candidate eligibility also uses this atlas's read depth.",
                      "coverage_qc": COVERAGE_QC,
                      "hpa": hpa, "skipped": skipped, "cell_types_with_fewer_than_three": short,
                      "regions": panel},
            "feature": f"methylated reads over all reads, pooled over the CpGs within {FLANK} bp of the gene's "
                       f"transcription start site; a region with fewer than {MIN_READS} reads in a sample takes "
                       f"the training mean",
            "index_check": {"cpgs_in_each_file": N_CPG, "cpgs_in_the_rebuilt_index": n_cpg,
                            "chromosomes_taken_unmasked_from_ucsc": list(MASKED_IN_THE_ANALYSIS_SET),
                            "order": list(CHROMS),
                            "not_in_the_index": "unplaced, unlocalised and alternate sequences",
                            "check": f"the {2 * CHECK_FLANK} bp about the start of one constitutively expressed "
                                     f"CpG-island gene per chromosome: covered in at least 90% of samples and "
                                     f"below {UNMETHYLATED} methylation in 95% of them",
                            "check_promoters": check},
            "n": int(len(df)), "n_features": len(feats), "features": feats, "split": per,
            "split_rule": "units are divided 50/20/30 by a hash; the seed is the first for which every class has "
                          "at least three training, one dev and two test samples, a condition on labels alone",
            "split_seed": int(seed),
            "unit": "donor proxy: samples sharing laboratory, age, sex and race; no donor identifier is available "
                    "for the selected samples, so donor overlap across splits is unverified",
            "units": int(df.unit.nunique()),
            "feature_train_p01_p50_p99": {f: [round(float(v), 4) for v in np.percentile(tr[:, i], [1, 50, 99])]
                                          for i, f in enumerate(feats)},
            "versions": {"numpy": np.__version__, "pandas": pd.__version__}, "seed": SEED}


PREPARE = {"EPI-01": prepare_blood_chronological_age, "EPI-02": prepare_blood_current_smoking,
           "EPI-03": prepare_methylation_tissue_origin}

# sha256 and name of every sample's hg38 .beta file of GSE186458 (sorted cells; GEO samples GSM5652176-GSM5652382)
BETA_FILES = """
65df2cc2ae79a13c1da998784e74afbff723963caee08d31cb335364899b7cf8 GSM5652176_Adipocytes-Z000000T7.hg38.beta
e2745e6e7b5c3d014202b8b788cc07430f89ec7805e1a380e2143e2faeb40134 GSM5652177_Adipocytes-Z000000T9.hg38.beta
b3bd811ca30eb3370362cce6ca7c5c318b660192a76dbb7dcd4934ac1d84b0f0 GSM5652178_Adipocytes-Z000000T5.hg38.beta
4ac2a2896f5d4897fad3b18123b9f04a4532461191f6916ba133a4325371e9b4 GSM5652179_Aorta-Endothel-Z00000422.hg38.beta
d8822a0664feb059ce72a6ad0964f152b769d9ad02921b2e2e70c2bc8524ea7c GSM5652180_Aorta-Endothel-Z0000043G.hg38.beta
97bc4b29f7f1852a9252f243b5daad3fde1b1eeb01c6e4f6c5e52661d5bf37c9 GSM5652181_Saphenous-Vein-Endothel-Z000000RM.hg38.beta
759f7e81ef26a40e60e6f7e95c6071cc56e01a58f6ad0d994e0a2081f478a3fc GSM5652182_Saphenous-Vein-Endothel-Z000000S7.hg38.beta
b66467a50d712a9e324d7edb4cb499804dd9f22b19a9380ee0fa52e66b5584e0 GSM5652183_Saphenous-Vein-Endothel-Z000000SB.hg38.beta
099e8ed53e0e186ee70efed12f51d54babeb4ec9023eb76e15e492106f04f964 GSM5652184_Kidney-Glomerular-Endothel-Z000000Q5.hg38.beta
7f560ae4515a50df01ba13d2e3825b193a4b046358fc3073c687d5c39921fda9 GSM5652185_Kidney-Glomerular-Endothel-Z00000443.hg38.beta
07955c6711c46f3eb480593f788e271b0832e3a55c3208b5e460923c42c2316e GSM5652186_Kidney-Glomerular-Endothel-Z0000045J.hg38.beta
41387107013449d054a33f86fa4359ab51645720049900213115d4dd1624114d GSM5652187_Kidney-Tubular-Endothel-Z000000PX.hg38.beta
5599e3bb8514be43502aa9eb987ee3a6692cb62a5055f0b4a9be4bfe184b1bb6 GSM5652188_Kidney-Tubular-Endothel-Z000000Q3.hg38.beta
90fe1c5d72e1e911de311c5b2422476abe89b74caf69c377511a7c5ae02cbf35 GSM5652189_Kidney-Tubular-Endothel-Z0000042R.hg38.beta
6a7f95d89fbe70919b076930bec581ec2a58a1d667ecb6b5be88df46513f1c5d GSM5652190_Liver-Endothelium-Z000000RB.hg38.beta
0110a34a0428924378e82dd9c3a67b55425b6587e4678844560d8e813961139e GSM5652191_Lung-Alveolar-Endothel-Z000000Q1.hg38.beta
a0c331c7d9fb95e093941989da8e18f3ce2dde5959f7c9dd8c2ff78a3f71198b GSM5652192_Lung-Alveolar-Endothel-Z000000QK.hg38.beta
9470d0aadf6e55433f3ca6c6b3ed2a54808f6a1de0a03c337a492a29dc02f8cf GSM5652193_Lung-Alveolar-Endothel-Z0000045H.hg38.beta
a58c0a3225235eb3f04b3db7c30b525cbdffced9048d449aea2c7a4a568056f2 GSM5652194_Pancreas-Endothel-Z0000042D.hg38.beta
582574f70196c3214f0f570a7de9ce8252a32e696c08a5f72d958dc30aa1d366 GSM5652195_Pancreas-Endothel-Z0000042X.hg38.beta
20b71a9e93e39f45a5aee186414a1d68a8e59bb1f12ef51a6e44f4e8d8f07894 GSM5652196_Pancreas-Endothel-Z00000430.hg38.beta
ee34e2c5b59e7a1fe8eb4e475d0d5445626c7911628d86628a39e572885fcd22 GSM5652197_Pancreas-Islet-Endothel-Z0000042Y.hg38.beta
e9809fa2379ecf2cc21690f6200b12de0f86fd89f394522575e1f7d396a4800f GSM5652198_Colon-Fibroblasts-Z0000042A.hg38.beta
a516f405ceb6ff6b2551018ed683021c8cdf96010f5145e2698bf1a47e52b7fd GSM5652199_Colon-Fibroblasts-Z0000042C.hg38.beta
3635962abb3d5c492aaee7391ade0d7991d2396960930eec93c0cdbe61426e76 GSM5652200_Heart-Fibroblasts-Z0000043R.hg38.beta
6eba0505b65b5258f0180f2fadb762681a0e04742f11f503cf9ae4612fe18572 GSM5652201_Heart-Fibroblasts-Z0000041V.hg38.beta
f2cfbdac3c5c565d2aaecc372ded3a06b97ffea4174ebebe8b33b7ae5589fbe2 GSM5652202_Heart-Fibroblasts-Z0000041W.hg38.beta
6741f6a1e56d0390f0cfd8e906fd45070f98b3a15167c7e4ae9a79d51935901a GSM5652203_Heart-Fibroblasts-Z0000041X.hg38.beta
c3f243c7c700355fd037018de692661152486526298f6ae1ad4ec742a8bb406f GSM5652204_Dermal-Fibroblasts-Z00000423.hg38.beta
0949a36de253034cbb37e36dd5eee131f1db376b111e0505d80c657985f4b2f8 GSM5652205_Skeletal-Muscle-Z00000427.hg38.beta
30a733ce80f1413e6e9e71cdeabb5cf4d0a183d3dc26be82e2648fb0e2ab6199 GSM5652206_Skeletal-Muscle-Z00000429.hg38.beta
a1e2754ac5b0b91d82f9e9ceb8440266bf617d4ea6fce05e78dbaba828c9f591 GSM5652207_Aorta-Smooth-Muscle-Z0000041U.hg38.beta
d54f9fa5515cc497dc815d57bda4b223807645400e71715dc4745774ec09161f GSM5652208_Coronary-Artery-Smooth-Muscle-Z00000420.hg38.beta
44b4ab18c54e198721ca3f234c0ed168dcad86c51d73579b04f5e7a901c0f960 GSM5652209_Bladder-Smooth-Muscle-Z0000041Z.hg38.beta
8848b3108ec76d72e54c68131c03b0fd3995d888c278b71825f8f9cc66501855 GSM5652210_Prostate-Smooth-Muscle-Z0000041Y.hg38.beta
808e0c00029a62b733df851cecaab9541263d1d0562640a7ee043ebf713706ac GSM5652211_Lung-Bronchus-Smooth-Muscle-Z00000421.hg38.beta
6ea34a4ce275fe677b169833f2baa74a36542901c6cbb2d1b6e6d2ec234153f0 GSM5652212_Heart-Cardiomyocyte-Z0000044G.hg38.beta
172dc75d248ab198b18f46f0c89f5f00248ba571fe2732cb92428ba5f14110c8 GSM5652213_Heart-Cardiomyocyte-Z0000044K.hg38.beta
a56e10bfcfeea8fa67eabb05ec8bc219441bc92382a31a4a2cfac1423c47ac9a GSM5652214_Heart-Cardiomyocyte-Z0000044N.hg38.beta
7f30d21824314be65dcf7723e77095a552fc0756ef86a71dc1be9bae1ee54a47 GSM5652215_Heart-Cardiomyocyte-Z0000044P.hg38.beta
7c9262cb1e381383336d3d5d4ea159637811b221b6d58b4d53dcff3d4c4d08b2 GSM5652216_Heart-Cardiomyocyte-Z0000044Q.hg38.beta
098c852e1e655ea350c88bcb34b094fc0c87505327049b23e108d77d7904055f GSM5652217_Heart-Cardiomyocyte-Z0000044R.hg38.beta
0be35db3f899ec2540d00b4cdc14ca969812f61f3d8d4db6e1a1c91b49869e02 GSM5652218_Bone-Osteoblasts-Z0000042Z.hg38.beta
ad3fa429ed40a8cbf3f7103cc6f5b417077292610da4278a3045221bdf3a6c22 GSM5652219_Oligodendrocytes-Z000000TK.hg38.beta
3471f793a4d2202a6ba5c3bac79f20c36d3d6d74c9ed7dac8c0a107d213d5a89 GSM5652220_Oligodendrocytes-Z0000042E.hg38.beta
e0ef5a92faec50fba598b2bbf0b0d1a8c0d6190e0a2d9aa1eb091ec844a32a9d GSM5652221_Oligodendrocytes-Z0000042L.hg38.beta
636ef94acd50b11f8cfdbc7d62526cd57582c94f0276d9182b1bccf3f536561c GSM5652222_Oligodendrocytes-Z0000042N.hg38.beta
564b9f1338afa53029375cea2fc83b0fd6961c519ed2ab3e3095533f36adb28c GSM5652223_Cortex-Neuron-Z000000TF.hg38.beta
2cd6fd0c601cca30f42e75d2068c400e45ebdf675c5701c72005aad2d0c21532 GSM5652224_Neuron-Z000000TH.hg38.beta
e9118d58e15756237ad0edadb20f4f8c59b2dcdee06d8d0ea3acd865367298bd GSM5652225_Cortex-Neuron-Z0000042F.hg38.beta
299344bb13bd3733ebb920d8126d88fb17951058cbde8526368d494989402317 GSM5652226_Cortex-Neuron-Z0000042H.hg38.beta
4bb55594fdd716a5d696aef88d89e9be8a83f7cbb3fc2db31df69ea12aba46ae GSM5652227_Cortex-Neuron-Z0000042J.hg38.beta
f7cbe1bb8bb136523c8ec57f094fb7462cb0022933427e49769cd2a982523979 GSM5652228_Cortex-Neuron-Z0000042M.hg38.beta
2968ef81c29a9bd5093cb47333174e47849d4387443662f875fa6976b288fd58 GSM5652229_Cortex-Neuron-Z0000042P.hg38.beta
58d3c63376d96fb166d305cad739783cc600cb2a03a7fe7321581ba334e66d9e GSM5652230_Cortex-Neuron-Z0000042K.hg38.beta
69ec6d2ea9899978d3dd7757ce63d8a8d6b454e8b48f7093ed68db30ab6f9e1a GSM5652231_Cerebellum-Neuron-Z000000TB.hg38.beta
86b3bc0db279588237ed06a80e0fbdfb6318b0a62a1c85cafbf935dee530ec9c GSM5652232_Cortex-Neuron-Z000000TD.hg38.beta
d99174b4ec783cb9155dcabbeeb3b722cbc8f9ec6d3b5896d8871b2a3d1ec645 GSM5652233_Liver-Hepatocytes-Z000000R3.hg38.beta
05bfc2791406a0ebad241f45bfc0289966db90f29912ada484f36dcfe675cd8e GSM5652234_Liver-Hepatocytes-Z000000T3.hg38.beta
69cc0cf30164f16097a80eebe4f7e63a98b4a0b38a62c2d1badabf1c5af25a65 GSM5652235_Liver-Hepatocytes-Z0000043Q.hg38.beta
6ae334d5afe46796988483f46594163ce1ba1c978724ba34f9af501c897f8405 GSM5652236_Liver-Hepatocytes-Z0000044H.hg38.beta
7a912d5e88556ea93a895115322c0f90b4d0cb3e8e257276604299a6249a63a3 GSM5652237_Liver-Hepatocytes-Z0000044M.hg38.beta
3a152a725dacad7899ac6f9cecb9c88abe1d20341acf5afd1f522328cdb2b3c4 GSM5652238_Liver-Hepatocytes-Z00000431.hg38.beta
0919d849727dc37a97ff8cebb667e0d4e94bc1bb77f5578522226db061437380 GSM5652239_Pancreas-Duct-Z0000043T.hg38.beta
21312ce8ffd8d042767cbfee3e732c08e4eb01ae20e07bfcaa70b992c84e488d GSM5652240_Pancreas-Duct-Z0000043U.hg38.beta
6431f85b5aa8b1939c1b8015fe003e6153d1d65691cffb71bbf228472da056d5 GSM5652241_Pancreas-Duct-Z0000043V.hg38.beta
62492b4318d5561f3570d4927a4c83877e8ee0b3bc4f9bad9ec8d165f060e373 GSM5652242_Pancreas-Duct-Z000000QZ.hg38.beta
8dc4e1e9a6ecd63fca95856834f29aefd08d2f1d44ea604246c4cfc33344997a GSM5652243_Pancreas-Acinar-Z000000QX.hg38.beta
3a9e9222c2cb946121d63757ea7e3c62d25f94da86d664b6b7960bf2754c4390 GSM5652244_Pancreas-Acinar-Z0000043W.hg38.beta
914c0a3657a391750eb7c7d73387f539111c299f4038e3110b900683de5a8048 GSM5652245_Pancreas-Acinar-Z0000043X.hg38.beta
5d661b7c14b14e4588f9070d9bcdb792e817f825c23927273a7fdd9e0dadaf44 GSM5652246_Pancreas-Acinar-Z0000043Y.hg38.beta
800242b1d51589cc5e1ce359b40f0c95272741fa6e03ef881d4777934d74beb8 GSM5652247_Pancreas-Delta-Z00000451.hg38.beta
7b3f14f41adada72652e608b1f20a34b63985e5b7768ca63a0fd88210dad1179 GSM5652248_Pancreas-Delta-Z00000454.hg38.beta
4a77f8612ed694fa0a6fc9d04ca484b499261b3d14f6c9c49822c0d197dc7403 GSM5652249_Pancreas-Delta-Z00000457.hg38.beta
80bef12de447fe1190309de322c2378af54c43c7789bd552302dc65ae5d9b951 GSM5652250_Pancreas-Beta-Z00000452.hg38.beta
a1d0c2d6c786c4a379d6a8464608e70a091174ca94e5c10eed745ec6e70919fb GSM5652251_Pancreas-Beta-Z00000455.hg38.beta
ceae7073e8457e598bb8121a6df6709679d88079f15920ae5d966277fcdcc174 GSM5652252_Pancreas-Beta-Z00000458.hg38.beta
8941bd18f78d68e874f696a59ef5a6b52f31e65d2b332603a9081c76cef4ecf4 GSM5652253_Pancreas-Alpha-Z00000453.hg38.beta
cda46d7e1d41339248bd03f65c1233238392e38f97d032842bc76d3766dea1de GSM5652254_Pancreas-Alpha-Z00000456.hg38.beta
9b4e839b0e15c72bb443de282747a89da639ff0bf7b8acde299a5eaf3106850a GSM5652255_Pancreas-Alpha-Z00000459.hg38.beta
f642b2b8d8d1e904940cb4b5f08af69b58391749702f81ffa51a4b704c389ba8 GSM5652256_Kidney-Glomerular-Epithelial-Z0000045K.hg38.beta
b6e73d2071a92a7c3e54a648aa9c6060be68e8c1a792062b3a4fae3dee9bf2a7 GSM5652257_Kidney-Glomerular-Epithelial-Z0000045L.hg38.beta
1b7b0900ae230240b4e0cf4ef2c0a1b1f3a8d1fe6f2fe4eb52587016b6c38c05 GSM5652258_Kidney-Tubular-Epithelial-Z000000QH.hg38.beta
eb6e0034534475d878f44897a6257fd69343ba2b874e386d69dec113d2db2be5 GSM5652259_Kidney-Tubular-Epithelial-Z0000043Z.hg38.beta
9c59306be821850cd7f536f8f5bc603c30e4aebadae038bd6fa9d5ec6b1e6d10 GSM5652260_Kidney-Tubular-Epithelial-Z00000440.hg38.beta
64faeb714ad7f646cbf29089168e7c92ef5c8cf82f23b485d0931f597e0190c0 GSM5652261_Kidney-Glomerular-Podocytes-Z0000042W.hg38.beta
3b94aee1f08f062ded81185af2fae2e0fb30fff18a0de979aa610e76db61c37c GSM5652262_Kidney-Glomerular-Podocytes-Z00000441.hg38.beta
9c919af507de18c9f00370641b4962b4284b69ce8859ee0945129f411b168e9a GSM5652263_Kidney-Glomerular-Podocytes-Z00000442.hg38.beta
24920a74f1dee5618937f7c553282db1bab145d752040a76f60361b9fdc2621d GSM5652264_Thyroid-Epithelial-Z0000042S.hg38.beta
807bda51bd6160602f3e3fe1a0c563776bf36c33b16b49f3747a5d6d84b7605c GSM5652265_Thyroid-Epithelial-Z0000042T.hg38.beta
1402c1e8fd1772235707bc87a3f60239c285ebb51b700e52ac1cd547486ef8a3 GSM5652266_Thyroid-Epithelial-Z0000042U.hg38.beta
15784bcd06e5bcea432e57a2ba568cac037e24d3cd876a66e74df3a97f111c12 GSM5652267_Fallopian-Epithelial-Z000000Q7.hg38.beta
f25db1ac9415c1d5295b1e6e89d052f93dbd40866a7f21e43c6d31960884afc5 GSM5652268_Fallopian-Epithelial-Z000000S9.hg38.beta
03f9c0755803d1f63fe301cbd5cb23b6b7654ced410fb3038ced437802dffc84 GSM5652269_Fallopian-Epithelial-Z000000UV.hg38.beta
8104e8429996fe93cebd82d1506cb0af130e49022dc53e295201349ef42109b1 GSM5652270_Ovary-Epithelial-Z000000QT.hg38.beta
4c5e027421beaa380ec2e9dcdadb970597c54c9f169ba8e50ce5ddbb9efc2690 GSM5652271_Endometrium-Epithelial-Z00000434.hg38.beta
3551d09392d2bc33b2c2f02fcdd0fdab36197daced435ec4a6767b4f608460d7 GSM5652272_Endometrium-Epithelial-Z00000435.hg38.beta
a83a9f2cfd19efab9d30506e577f0fc6e551f819683194952bf00519f3b00193 GSM5652273_Endometrium-Epithelial-Z0000043S.hg38.beta
ee0850f481f0776b1a25837d6958fe34b0d5f6a18e838b64436bef0a506e79a8 GSM5652274_Bone_marrow-Erythrocyte_progenitors-Z000000RF.hg38.beta
49a66f44664249398830eb13e18ca406793110c1d91caf335f7bd8406ace0f6f GSM5652275_Bone_marrow-Erythrocyte_progenitors-Z000000RH.hg38.beta
b56e72f76fd9369e811a98300ae84d91126e03d0ce94a53c0a89b8a02dc5bb44 GSM5652276_Bone_marrow-Erythrocyte_progenitors-Z000000RK.hg38.beta
f767656ecfd908a4f6e193e78d9d89c9820a5784a5181a92a427091ed2c0cd90 GSM5652277_Blood-T-CD3-Z000000TV.hg38.beta
c2719bebed7da5dcba203797527c9814f7e384729b3b08c19f8030f18d6a7b9c GSM5652278_Blood-T-CD3-Z000000UP.hg38.beta
d24c796a33da52954baf3fb2c79df312be9bfe6578a5241d85207be3f8740016 GSM5652279_Blood-T-CD4-Z000000TT.hg38.beta
1dcd833c989f7245d88cbed2aedf59c9abb8c5a21b8c6ab589337673d895c3d3 GSM5652280_Blood-T-CD4-Z000000U7.hg38.beta
0ff19598f99e2229c95d4be4c404758d144965fa83b4bb67521a8773ca333091 GSM5652281_Blood-T-CD4-Z000000UM.hg38.beta
94834822a3e561165a7cba0335782950f2efaebac1fa40dc1f33675f283f8f35 GSM5652282_Blood-T-CD8-Z000000TR.hg38.beta
78049cdc82afb047d4614acdc55e687dc452f70a3cbf0467410f13ff5a5f453d GSM5652283_Blood-T-CD8-Z000000U5.hg38.beta
a65ded0d90c4ae2ee49c30662ca961e5e0f581553463278774427d9cc90d9716 GSM5652284_Blood-T-CD8-Z000000UK.hg38.beta
af82a60aff5b8ab805f932e87f6a59ec3c30c5482d28bcc9e7f2bc4d57406d7b GSM5652285_Blood-T-CenMem-CD4-Z00000417.hg38.beta
7e69e1b39e0f7fc32106e1a7440ebba58f6cbecff430c67f41f5cbb188efcdbb GSM5652286_Blood-T-CenMem-CD4-Z0000041D.hg38.beta
e4c9682a36175fff87986e3ca533c2fffbe620047c40961732f770b2dbb7156f GSM5652287_Blood-T-CenMem-CD4-Z0000041N.hg38.beta
cf0b9bd448274e1079e450742d6b7f8a1b7d0d7ac2b0bfa69e3c92f0f9bbf646 GSM5652288_Blood-T-Eff-CD8-Z00000419.hg38.beta
e15a63db12a4a1e483ce6a2b727b3472cb8427d8a9f2f65624a2d8e1009e1ae3 GSM5652289_Blood-T-Eff-CD8-Z0000041F.hg38.beta
43ec5eb318b5124b9596b773680f689201044001116232f2acf859197dbc88a4 GSM5652290_Blood-T-Eff-CD8-Z0000041Q.hg38.beta
acc90de1d69931798121a2259bb59ed9e97be1a7d1997a9518e6f5ce340328aa GSM5652291_Blood-T-EffMem-CD4-Z00000416.hg38.beta
fedaac03111242f117ce5d6598bd7579b63b5ea19acab972f57c1fe43d939c57 GSM5652292_Blood-T-EffMem-CD4-Z0000041C.hg38.beta
3ba563ed691ec95a2ce4061839f3cf237e19dc011ee090027f2b827a13adec83 GSM5652293_Blood-T-EffMem-CD4-Z0000041M.hg38.beta
41d6ab4c1333083c1161d7806b8e6485b8350578f2d981455c029cb2ea29b544 GSM5652294_Blood-T-EffMem-CD8-Z0000041A.hg38.beta
a3ea2bb843c40a64264de0d48ecc201dc1f3867dfd6a4ca4cfc213f43cb2d72c GSM5652295_Blood-T-EffMem-CD8-Z0000041G.hg38.beta
11a82deae29b65bc78b75241fe020d85ebacdc8e27e7df8a8c379b1663bfe4f8 GSM5652296_Blood-T-Naive-CD4-Z0000041E.hg38.beta
5f0e34137628502beef48b7ff9b8c2289f380588202ea3492f1b69b5236dda64 GSM5652297_Blood-T-Naive-CD8-Z0000041B.hg38.beta
28f666998c58fbee766f192a46cebfd3c8172f0d165713c9062bb8d26a632816 GSM5652298_Blood-T-Naive-CD8-Z0000041H.hg38.beta
98b62c29444267ee35be9c8e43a4e8d2c496ed5111f4110dcb394607bb6f45d1 GSM5652299_Blood-NK-Z000000TM.hg38.beta
890abc8a88b9dd51c7562bd3657ac0ee6234f3c2eaafdd3eed48242cc6ebf9aa GSM5652300_Blood-NK-Z000000U1.hg38.beta
52ef8b21e9da7ac4f9203f44cf0e17a5a30c701f09d5b0c999d36d2ae5b77718 GSM5652301_Blood-NK-Z000000UF.hg38.beta
f2c33f9e58081d3a17744371b9a3f38a6b731aa63ef69f97a85f2b4616106d4a GSM5652302_Blood-Monocytes-Z000000TP.hg38.beta
4939997686b3e508bd2e6767cfeacfdf611e3ac51cda5b31eae1564959e29d33 GSM5652303_Blood-Monocytes-Z000000U3.hg38.beta
da477abdbcccf4d86cb5b355ca147dc60ee260e22d721a9498c2a0500978e61f GSM5652304_Blood-Monocytes-Z000000UH.hg38.beta
713f2b7f6cf57c060595dc6a3bf80d63669ea6d9724f17c74ac96b689ab00d22 GSM5652305_Colon-Macrophages-Z00000444.hg38.beta
1c9cc4a1af9df95ccc5df39628525f74ada307e24cf80a4f97bdbddfc079f540 GSM5652306_Colon-Macrophages-Z00000446.hg38.beta
a677d272ccbfe894c4800d0f81111f345e7cf8b3ce073f68182a97f96dd033eb GSM5652307_Liver-Macrophages-Z0000043P.hg38.beta
b210ba58cad039d1c29fdb0458bf693e845cf16cdf8725fb0153cf9bcf5d4579 GSM5652308_Lung-Alveolar-Macrophages-Z00000448.hg38.beta
7ec2c38fd562b60f0da988d15b6688b930f8b6f30cd56beb8279a8fa00378a77 GSM5652309_Lung-Alveolar-Macrophages-Z0000044C.hg38.beta
17fe58341e61986d8db639c5c85e9c32659a1bfd4b1cd91020a1e77954b7d17e GSM5652310_Lung-Interstitial-Macrophages-Z00000447.hg38.beta
d4c9364dd05977fad264797b334989967caa2fd80b6086a0225cfda44657cb74 GSM5652311_Lung-Interstitial-Macrophages-Z0000044D.hg38.beta
2373609fe2944731881aa01c3906782fc6a2072ded561bf459cf75df305a02ad GSM5652312_Lung-Interstitial-Macrophages-Z0000044E.hg38.beta
7e782a8526c0be55e8c5f7d138b34f3b41e8c2fad7b57c7d9c5098a5a3d9831a GSM5652313_Blood-Granulocytes-Z000000TZ.hg38.beta
0e23fe9bd101bb57ab755ba866b29e8c8539d7ad53c10b8795f8bfde6b0584a4 GSM5652314_Blood-Granulocytes-Z000000UD.hg38.beta
e419bf0536c1d309f8dd6ae09f9bd4f75e2ab1244dfcc0c93f0c04171551a47a GSM5652315_Blood-Granulocytes-Z000000UT.hg38.beta
1997c3a6eccac3804b6418566f2ed982f8fc661a1eb97ac47fea944872acb21b GSM5652316_Blood-B-Z000000TX.hg38.beta
108e2d78c06c0eb84e920d43d1861a09f6e5abb0a6e358461be9758e1682f8ef GSM5652317_Blood-B-Z000000UB.hg38.beta
60b48d4fe5a85d20ef50aeb29a4e3132ebea19f8e60faf35e2af55299e21b574 GSM5652318_Blood-B-Z000000UR.hg38.beta
299072f2eea65fda5bd080509fd4851bd7c3687ca7f67a799697f9076a4ca0bc GSM5652319_Blood-B-Mem-Z0000041J.hg38.beta
eec51b604edcad914f4a667796a86648f23c594480946266a6dc75aead4191bc GSM5652320_Blood-B-Mem-Z0000041K.hg38.beta
73ec04bd15f5a19fe82c0ed811b9280197fd7102b35549275336927b901d3e13 GSM5652321_Epidermal-Keratinocytes-Z00000424.hg38.beta
a2ac7127fed82c380ea71bd15883ee83827abc558d4136a2ae683f90114f0e66 GSM5652322_Tonsil-Palatine-Epithelial-Z000000QF.hg38.beta
be1b540eec70579b3744dd9f6be677fc875d4c742a07b3ca1d5beda030020323 GSM5652323_Tonsil-Palatine-Epithelial-Z000000RP.hg38.beta
92fa740882b9cdbd11f87b057081ff02c7fb884e823ecb771e71f7c1080c6d5f GSM5652324_Tonsil-Palatine-Epithelial-Z000000RR.hg38.beta
0a97d51b3e2e266de91fa02ba0fe54f1c14b8a48a787a8c5c7a98cece08f3302 GSM5652325_Tonsil-Pharyngeal-Epithelial-Z000000Q9.hg38.beta
70332ea623f4c0e1435701b3b98c29626d3820b88205012e6ba5e72b4c45dbfe GSM5652326_Tonsil-Pharyngeal-Epithelial-Z000000S1.hg38.beta
61c16d521fb46cf8e0e62e7288b94c927697c8d7d97354fa4a81efa792914f10 GSM5652327_Tongue-Epithelial-Z000000QV.hg38.beta
accb5074a6092481a3dbb9e11b5c46d9bc85cbda4bf7618a307332fff2a5596c GSM5652328_Tongue-Epithelial-Z00000449.hg38.beta
edfc7eed17283aac4b28039e63918a13c68182de55c231a5a1f24c6ffb301e6d GSM5652329_Tongue-Epithelial-Z0000044F.hg38.beta
df24a13e3382bc40b99cb512f10a0d302f809f4ac0328119c88384a3df8b2f6a GSM5652330_Tongue_base-Epithelial-Z0000044B.hg38.beta
19c7f4e08eec90a92258ef5e330ee57d6a57d160e0eafa65cb9538cdb9ad670c GSM5652331_Larynx-Epithelial-Z000000QB.hg38.beta
c94044986713bdbabe8f6f58ee78cc8e1a1296f28b865451cf460601e28a9253 GSM5652332_Esophagus-Epithelial-Z000000PZ.hg38.beta
80c40101ac189dfc7aaa4909affc66edc4e0087297c13bb94a4fc90a84a36568 GSM5652333_Esophagus-Epithelial-Z00000426.hg38.beta
b02f9ee987ebfe1ff9e31661b35509833edea1059e488602e01022408dc2c47a GSM5652334_Pharynx-Epithelial-Z0000044A.hg38.beta
2c67e1c65044e9bfac5716af01647e176000610929d8f04e14d2d8e1a099fb77 GSM5652335_Lung-Bronchus-Epithelial-Z000000QD.hg38.beta
86ae708b494210022f7a2f592eea38a32e5b57fbf10b33954bde6735ebd0f606 GSM5652336_Lung-Bronchus-Epithelial-Z000000RZ.hg38.beta
5094486ab07f7f5d0e901d3e463fa3e629e7287ce1c2625d918d947d871cb83f GSM5652337_Lung-Bronchus-Epithelial-Z000000S5.hg38.beta
d0e991211da961bda6987da858fefbb1552d5dae6dd3d3b9bc0091cac6334341 GSM5652338_Prostate-Epithelial-Z000000RV.hg38.beta
ab70532bb52f3833c4b98d76f4784b1f9c5a9ef562453acbd9c104db48a6a248 GSM5652339_Prostate-Epithelial-Z000000S3.hg38.beta
519cd3a68ab4c6f28ab5057eedd672e58ffa9a9c618abdb3e4f3319ddcb4d012 GSM5652340_Prostate-Epithelial-Z0000045F.hg38.beta
c0f413bea87253b9bf7c398d62e2fcf343f3930a0086df6e158d183a59645888 GSM5652341_Prostate-Epithelial-Z0000045G.hg38.beta
bd5d5d113f7c9eeae7e54fb8d3ab03d542e96c51b20aaeb903e1280982355983 GSM5652342_Bladder-Epithelial-Z000000QM.hg38.beta
86f6d33042ec3846922bd2a9db79f3dbadcf7402bd510c3eeff409e1c2b8c0c5 GSM5652343_Bladder-Epithelial-Z000000QP.hg38.beta
e92aa90421c0a52a427bc988a84013e8113a73ba6b8a5bda4566434883295d82 GSM5652344_Bladder-Epithelial-Z0000043F.hg38.beta
a02b49b9fb54d6bf86216a48f3c2ec36b549bb61ed2d168585722e29e46abe44 GSM5652345_Bladder-Epithelial-Z0000044L.hg38.beta
e25e6af2b79699f95d0563c3b01a1179524dee7d26db8a859989d65d88bbaae1 GSM5652346_Bladder-Epithelial-Z00000450.hg38.beta
2292b79629bffbc6d18f43cfeb07ece747d5f1968ed51ae2f4ab79b5c00d0cef GSM5652347_Breast-Luminal-Epithelial-Z000000V2.hg38.beta
31d814d3a37a23e394fdf04c1e026994bba296d45f1fc4a98d4418030e2f4502 GSM5652348_Breast-Luminal-Epithelial-Z000000VJ.hg38.beta
46507314a72f3690a2954f4760f33aafa17f2b346d16d1507774a5ba5f032019 GSM5652349_Breast-Luminal-Epithelial-Z000000VN.hg38.beta
f765352ac80b2230ab0e2938d1c8ce6ede5dc53f824e8c362d45ba2df0299050 GSM5652350_Breast-Basal-Epithelial-Z000000V6.hg38.beta
d4f0c37128729e88907c990315aa9d7433cca584b7a9567f3c340c4bf09cdb4a GSM5652351_Breast-Basal-Epithelial-Z000000VG.hg38.beta
997e43a7f2fcea29620ebed8ef28f1abdf18737fe70b9a03815d08de9a573025 GSM5652352_Breast-Basal-Epithelial-Z000000VL.hg38.beta
f1a7b0bb55c632d29c461ae1b14f13f3d33723411b21c179783f4764f893ef57 GSM5652353_Breast-Basal-Epithelial-Z0000043E.hg38.beta
a9beaa97ec3dcf31973b5cda62fcd4415034fb9004bd808c34ab0ff67c35e711 GSM5652354_Lung-Alveolar-Epithelial-Z000000T1.hg38.beta
dfe2407706dd07c132614586b603e5a9848650c02c3364849771e06049c3b525 GSM5652355_Lung-Alveolar-Epithelial-Z000000VC.hg38.beta
62e7d2a1b0a22957cd895aabc92849b5445744feb7d52a5ef113807a87907e2a GSM5652356_Lung-Alveolar-Epithelial-Z000000VE.hg38.beta
ee34124bfae6309d3fb26ae7d492ff038d12ac9adcf7ecd092c4e7476e089bb2 GSM5652357_Lung-Pleura-Z0000042B.hg38.beta
41117054012f706149e5e72873b6ff7d298a55bacd73bc8679726b81e5c4b767 GSM5652358_Gallbladder-Epithelial-Z00000432.hg38.beta
76dd3fee3d5f0e8cf98dfd98e3975ac8b6e0b0a78ca17687f4b87bb13f30e90e GSM5652359_Gastric-fundus-Epithelial-Z000000RX.hg38.beta
60a9fb21be8137c4e62bbc6d7f2d0e6e805cec14ba757a0b9f121b8d20f56dc1 GSM5652360_Gastric-fundus-Epithelial-Z000000SK.hg38.beta
5fce3ee3e09da2a28ddb822b8e9727376bdc8e4dee63cab56d9d2116c50f3ba8 GSM5652361_Gastric-fundus-Epithelial-Z000000SV.hg38.beta
d2117484b3e83cb0d52e3692c5daf251041eee9ad7c0b70162fb6e0967df7235 GSM5652362_Gastric-body-Epithelial-Z000000SD.hg38.beta
c14ea726ecb1b922bec63c03782edaef4ed2353e026105dc806b6220bdd39892 GSM5652363_Gastric-body-Epithelial-Z000000SM.hg38.beta
55af0917abc0c384abcdd32227343d7aea520a4ca1b8f1f118ee33f59ea74375 GSM5652364_Gastric-body-Epithelial-Z000000ST.hg38.beta
85823779bf4fa867e79b80759a1ed927a415860912a5292d4b76877e0c46802f GSM5652365_Gastric-antrum-Epithelial-Z000000SF.hg38.beta
5b7eb054979072d0df420b75975b73115cd5590471944fd86e10f6115c35d92e GSM5652366_Gastric-antrum-Epithelial-Z000000SP.hg38.beta
c6f48b4eb4bb8baba72c3aa592e4b5aec70809f773110fff01a2de5b99224bec GSM5652367_Gastric-antrum-Epithelial-Z000000SR.hg38.beta
7fa4c963880118f1ae69b3eb41cc93726a3f4b1eb0f84ed64edfb2e516515691 GSM5652368_Gastric-antrum-Endocrine-Z00000437.hg38.beta
b02957a82052937ef56ffa73064519efa591faafd020b9e24f6bee94dbfaac0e GSM5652369_Gastric-antrum-Endocrine-Z00000438.hg38.beta
d26ccad8ff7a4f0dcbeecc6b704911ec5f7fe81b3fc31fd98ace21402bf81a4b GSM5652370_Colon-Right-Epithelial-Z000000V0.hg38.beta
73229dbb8ece91f5c75fd44c030b9227d676f28c4933a9cb45b4d12a3cb2cc23 GSM5652371_Colon-Right-Epithelial-Z000000V8.hg38.beta
efa3d024d23522f2b18540076178962837c8cedf9ee0c01f30f41ce534d235a0 GSM5652372_Colon-Right-Endocrine-Z0000044S.hg38.beta
a5b2c92b1a058409709ca514dde0a537a91abf5c8ecec333bd3e5ec594518ca7 GSM5652373_Colon-Left-Epithelial-Z000000VA.hg38.beta
4d0db00b3373dcf64ef0692f1fb06574ed0ab75fe16f9579398ed4ce26cf4793 GSM5652374_Colon-Left-Endocrine-Z0000044J.hg38.beta
053a6515c6211ca3ea57770d9de6d78f04cf396ed46bc979837c940b114f538e GSM5652375_Colon-Left-Endocrine-Z0000044T.hg38.beta
61e47ea4f4ede722e5d204e685c92d28c6830f4c48f2778fea8400e72e57db0a GSM5652376_Colon-Left-Epithelial-Z0000043B.hg38.beta
b133c34c5d096035f3e16e7077de3dcf33d36cb64bfb78e1bcc6d329ca7e0e20 GSM5652377_Colon-Left-Epithelial-Z0000043C.hg38.beta
0d0cd57cda5abbcbe76dd22e7e1916df7ba6d8ca41927e3f7ab9ac059cc44abc GSM5652378_Small-int-Epithelial-Z0000042V.hg38.beta
9c3c564c6e114e069b7cafb39504200184af119a73fc8f7c0e4a9af93c230235 GSM5652379_Small-int-Epithelial-Z000000RT.hg38.beta
d5de2c0b8ead9f20da7c98a85d98882e9b59ca9b613200a198af90e9973c5190 GSM5652380_Small-int-Epithelial-Z000000UW.hg38.beta
b42169708484514acbaef39227dd4a5b0ce0914155b6e2d028810aa333a0d2b6 GSM5652381_Small-int-Epithelial-Z000000UY.hg38.beta
2750bd7366123a0f931ec249faa92f0bd0e20867bde76a53bb086d8ae13bdfb7 GSM5652382_Small-int-Endocrine-Z00000436.hg38.beta
"""
