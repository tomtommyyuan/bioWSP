"""CLN-08: viral against bacterial acute respiratory infection, from the blood expression of named genes.

Source: Tsalik et al. 2016, Sci Transl Med 8:322ra11 (doi:10.1126/scitranslmed.aad6873; PMC4905578); NCBI GEO series
GSE63990: 280 Affymetrix HG-U133A 2.0 arrays (GPL571) of whole blood of 273 subjects with a community-onset acute
respiratory infection or a non-infectious illness, sampled at presentation. Read here: the series matrix (sample
records and the depositors' RMA-normalised log2 values) and the family SOFT file (the platform table GEO distributes
with the series: probe set -> gene symbol, sequence type).

- Label: the sample characteristic `infection_status`, a physicians' adjudication from the medical record: viral = 1,
  bacterial = 0; `non-infectious illness` is left out.
- Items and units: one patient (the first-run array of a subject; the second-batch re-runs of the seven bridged
  subjects are never items). Subjects whose arrays agree on what a person's genotype sets (a label-blind identity
  screen on the residuals after 40 components of variation are removed) form one unit and stay in one split.
- Split: test = every patient of the second batch (one laboratory project with both classes); of the first batch, the
  bridged patients that calibrate the batches are train, the rest are ordered by sha256("0:" + unit) and the first
  quarter is dev.
- Inputs: per gene, the mean of the probe sets that the platform table assigns to that gene alone (control probe sets
  excluded); second-batch arrays minus the per-gene median of (re-run - first run) over the bridged training patients;
  then x = (v - mean) / sd per gene over the training items.
"""
from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCE = "respiratory_infection"
SERIES = "GSE63990"
URL = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/{SERIES}/"
FILES = {  # name: (path under the series' folder, file, sha256)
    "matrix": ("matrix/", f"{SERIES}_series_matrix.txt.gz",
               "e3d9af075561c60d1acca14259c1cd175938cdeb9e557d61f31154a0ef10e412"),
    "soft": ("soft/", f"{SERIES}_family.soft.gz",
             "f6b07f9f3e8449de0a50afc0dc3b0bc7b350670f787fda70cd4fc85e1de9fe47"),
}
SEED = 0
CLASSES = ["bacterial", "viral"]
STATUS = {"bacterial": 0, "viral": 1}                 # `infection_status` of the deposit -> class
NOT_IN_CONTRAST = "non-infectious illness"
# What the series record says it holds; the arrays are counted against it.
SERIES_SUBJECTS = {"viral": 115, "bacterial": 70, NOT_IN_CONTRAST: 88}
DESIGN_PHRASES = ("273 subjects", "88 patients with non-infectious illness", "115 with viral acute respiratory infection",
                  "70 with bacterial acute respiratory infection", "seven overlapping samples",
                  "280 total microarray experiments")
VALUE_DESCRIPTION = "RMA normalized and Log2 transformed"
PLATFORM = "GPL571"
FIRST_BATCH, SECOND_BATCH = "0", "1"
TEST_BATCH = SECOND_BATCH      # the held-out batch: one laboratory project with both classes in it
DEV_SHARE = 0.25               # of the units outside the test split

# The identity screen (label-blind): components of variation removed, probe sets compared, and the score at which two
# arrays are taken to be one person or close relatives.
IDENTITY_COMPONENTS = 40
IDENTITY_PROBE_SETS = 300
IDENTITY_MIN = 0.40

SPLIT_RULE = ("test: every unit of the second batch (batch 1 of the deposit; one laboratory project), whole. Of the "
              "units of the first batch, those of the bridged patients whose two runs calibrate the batches are train "
              "by rule; the others are put in ascending order of sha256('0:' + unit id), the unit id being the GEO "
              "accession of the first-run array of the unit's first subject, and the first floor(0.25 N + 0.5) of them "
              "are dev, N being the number of first-batch units; the rest are train. A unit is a patient; subjects that "
              "the identity screen attributes to one person or to close relatives are one unit.")
HOLDOUT = ("the test split is every patient of the second batch: one laboratory project, run in one stretch of array "
           "numbers, with both classes in it. In the first batch class and laboratory project are aligned and the "
           "two projects differ technically, so no part of it can serve as a test set")


def _raw(*parts: str) -> Path:
    return raw(SOURCE, *parts)


def download() -> dict[str, Path]:
    """The series matrix and the family SOFT file of GSE63990 (107 MB), checked against their sha256."""
    return {k: fetch(URL + sub + name, _raw(name), sha) for k, (sub, name, sha) in FILES.items()}


# ------------------------------------------------------------------------------------------------ the deposit
def read_series_matrix(path) -> tuple[dict, list[str], np.ndarray, str]:
    """({sample field: one value per array}, the probe-set ids, values[probe set, array], the series lines).
    The characteristics rows are kept as a list under "characteristics" (one list per row of the file)."""
    fields: dict = {"characteristics": []}
    series = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln.startswith("!series_matrix_table_begin"):
                break
            if ln.startswith("!Sample_"):
                key, *vals = ln.rstrip("\n").split("\t")
                vals = [v.strip('"') for v in vals]
                if key == "!Sample_characteristics_ch1":
                    fields["characteristics"].append(vals)
                else:
                    fields.setdefault(key[len("!Sample_"):], vals)
            elif ln.startswith("!Series_"):
                series.append(ln.rstrip("\n"))
        else:
            raise ValueError(f"{path}: no value table")
        header = [h.strip('"') for h in f.readline().rstrip("\n").split("\t")]
        ids, rows = [], []
        for ln in f:
            if ln.startswith("!series_matrix_table_end"):
                break
            p = ln.rstrip("\n").split("\t")
            ids.append(p[0].strip('"'))
            rows.append(p[1:])
    if header[0] != "ID_REF" or header[1:] != fields["geo_accession"]:
        raise ValueError(f"{path}: the columns of the value table are not the sample accessions in order")
    return fields, ids, np.array(rows, dtype=np.float64), "\n".join(series)


CEL_NAME = re.compile(r"(\d+)_(\d+)_(H133A2|HG-U133A_2)_(?:(\d+)_)?(.+)\.CEL\.gz")


def sample_records(fields: dict) -> list[dict]:
    """One record per array, in the deposit's order: accession, batch, infection_status, replicates (or None) and
    what the name of its CEL file carries (the lab's project and array numbers and its own label of the sample)."""
    out = []
    for i, gsm in enumerate(fields["geo_accession"]):
        d = {}
        for row in fields["characteristics"]:
            if row[i]:
                k, sep, v = row[i].partition(": ")
                if not sep or k in d:
                    raise ValueError(f"{gsm}: characteristic {row[i]!r} is not one `name: value` of its own")
                d[k] = v
        if set(d) - {"replicates"} != {"batch", "infection_status"}:
            raise ValueError(f"{gsm}: sample characteristics {sorted(d)}; expected batch, infection_status and, for a "
                             f"bridged subject, replicates")
        if d["batch"] not in (FIRST_BATCH, SECOND_BATCH):
            raise ValueError(f"{gsm}: batch {d['batch']!r}")
        if d["infection_status"] not in (*STATUS, NOT_IN_CONTRAST):
            raise ValueError(f"{gsm}: infection_status {d['infection_status']!r} is none of the three known categories")
        cel = fields["supplementary_file"][i].rsplit("/", 1)[1]
        m = CEL_NAME.fullmatch(cel[len(gsm) + 1:]) if cel.startswith(gsm + "_") else None
        if m is None:
            raise ValueError(f"{gsm}: the name of its CEL file is not in the form the others have: {cel}")
        out.append({"gsm": gsm, "title": fields["title"][i], "batch": d["batch"], "status": d["infection_status"],
                    "replicates": d.get("replicates"), "cel": cel, "lab_project": m.group(1),
                    "lab_number": m.group(2), "lab_label": m.group(5)})
    return out


def read_family_soft(path) -> tuple[dict, dict]:
    """(the platform table as {probe-set id: row}, in the table's order; {sample accession: {"fields": {name:
    [values]}, "ids": [...], "values": array}}) of the family SOFT file. The platform table is GPL571 as GEO holds it
    (NetAffx annotation of 6 October 2014)."""
    platform, samples, accession, cur, where, head = {}, {}, [], None, None, None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            c = ln[:1]
            if c == "^":
                kind, _, acc = ln[1:].rstrip("\n").partition(" = ")
                cur = {"kind": kind, "fields": {}, "ids": [], "values": []}
                if kind == "SAMPLE":
                    samples[acc] = cur
                elif kind == "PLATFORM":
                    accession.append(acc)
            elif c == "!":
                if ln.startswith(("!platform_table_begin", "!sample_table_begin")):
                    where = ln[1:].split("_", 1)[0]
                    head = f.readline().rstrip("\n").split("\t")
                elif ln.startswith(("!platform_table_end", "!sample_table_end")):
                    if where == "sample":
                        cur["values"] = np.array(cur["values"], dtype=np.float64)
                    where = None
                elif cur is not None:
                    key, _, val = ln[1:].rstrip("\n").partition(" = ")
                    cur["fields"].setdefault(key, []).append(val)
            elif c == "#":
                if cur is not None:
                    cur["fields"].setdefault("columns", []).append(ln[1:].rstrip("\n"))
            elif where == "platform":
                p = ln.rstrip("\n").split("\t")
                platform[p[0]] = dict(zip(head, p + [""] * (len(head) - len(p))))
            elif where == "sample":
                a, _, b = ln.rstrip("\n").partition("\t")
                cur["ids"].append(a)
                cur["values"].append(b)
    if accession != [PLATFORM]:
        raise ValueError(f"{path}: platform {accession}, expected {PLATFORM}")
    return platform, samples


def one_gene(symbol_field: str) -> str | None:
    """The gene a probe set is annotated to, if the distinct entries of its `Gene Symbol` field (separated by `///`)
    are exactly one."""
    names = {s.strip() for s in symbol_field.split("///")} - {""}
    return next(iter(names)) if len(names) == 1 else None


def gene_probe_sets(platform: dict) -> dict[str, list[str]]:
    """{gene symbol: its probe sets, in the platform table's order}, genes in sorted order. A control probe set
    (`Sequence Type` "Control sequence") is never used."""
    out: dict = {}
    for pid, row in platform.items():
        g = None if row["Sequence Type"] == "Control sequence" else one_gene(row["Gene Symbol"])
        if g is not None:
            out.setdefault(g, []).append(pid)
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------ identity
def identity_scores(V: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """How much two arrays agree on what a person's genotype sets: scores[array, array], between -1 and 1.

    `V` is values[probe set, array] of the probe sets that are not controls. Every probe set is centred within its
    batch; the leading components of the centred matrix are removed (illness, cell composition, handling); of what is
    left, the probe sets with the largest spread are standardised within batch, and the score of two arrays is their
    correlation over those probe sets. No label is used."""
    Z = np.array(V, dtype=np.float64)
    for b in np.unique(batch):
        k = batch == b
        Z[:, k] -= Z[:, k].mean(axis=1, keepdims=True)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    R = Z - (U[:, :IDENTITY_COMPONENTS] * S[:IDENTITY_COMPONENTS]) @ Vt[:IDENTITY_COMPONENTS]
    T = R[np.argsort(-R.std(axis=1), kind="stable")[:IDENTITY_PROBE_SETS]]
    for b in np.unique(batch):
        k = batch == b
        T[:, k] = (T[:, k] - T[:, k].mean(axis=1, keepdims=True)) / T[:, k].std(axis=1, keepdims=True)
    return np.corrcoef(T.T)


def subjects_of(records: list[dict]) -> tuple[list[str], dict[str, tuple[int, int]]]:
    """(the subject of every array, {subject: (index of its first-run array, index of its re-run)} for the bridged
    subjects). A subject is named by the accession of its first-run array. The two arrays of a bridged subject are one
    in each batch with the same infection_status, and the lab's label of the re-run is the lab's number of the first
    run."""
    by_rep: dict = {}
    for i, r in enumerate(records):
        if r["replicates"] is not None:
            by_rep.setdefault(r["replicates"], []).append(i)
    subject = [r["gsm"] for r in records]
    bridged = {}
    for k, ii in sorted(by_rep.items()):
        if len(ii) != 2 or {records[i]["batch"] for i in ii} != {FIRST_BATCH, SECOND_BATCH}:
            raise ValueError(f"replicates {k}: not one array in each batch")
        a, b = sorted(ii, key=lambda i: records[i]["batch"])
        if records[a]["status"] != records[b]["status"]:
            raise ValueError(f"replicates {k}: the two arrays carry different infection_status")
        if re.sub(r"_N\d+$", "", records[b]["lab_label"]) != records[a]["lab_number"]:
            raise ValueError(f"replicates {k}: the re-run's file name does not name the first run's lab number")
        subject[b] = records[a]["gsm"]
        bridged[records[a]["gsm"]] = (a, b)
    return subject, bridged


def identity_units(subject: list[str], scores: np.ndarray) -> dict[str, str]:
    """{subject: unit}. Two subjects are one unit when an array of one and an array of the other score at least
    `IDENTITY_MIN` (transitively); a unit is named by its first subject."""
    parent = {s: s for s in subject}

    def root(s):
        while parent[s] != s:
            s = parent[s]
        return s

    for i in range(len(subject)):
        for j in np.flatnonzero(scores[i, i + 1:] >= IDENTITY_MIN) + i + 1:
            a, b = root(subject[i]), root(subject[int(j)])
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {s: root(s) for s in parent}


# ------------------------------------------------------------------------------------------------ split, scale
def _rank(unit: str) -> str:
    return hashlib.sha256(f"{SEED}:{unit}".encode()).hexdigest()


def _cut(n: int, share: float) -> int:
    return int(np.floor(share * n + 0.5))


def split_units(units, test, train_by_rule=()) -> dict[str, str]:
    """{unit: split}. `test` is the held-out partition, whole. Of the other units, those of `train_by_rule` are train;
    the rest are put in ascending order of sha256("0:" + unit), and the first floor(0.25 N + 0.5) of them are dev, N
    being the number of units outside test; the others are train."""
    units, test, forced = {str(u) for u in units}, {str(u) for u in test}, {str(u) for u in train_by_rule}
    if not test <= units or not forced <= units - test:
        raise ValueError("the test units, or the units that are train by rule, are not units of the right side")
    rest = sorted(units - test - forced, key=_rank)
    k = _cut(len(units - test), DEV_SHARE)
    if k > len(rest):
        raise ValueError("more dev units asked for than there are units to draw them from")
    return ({u: "test" for u in test} | {u: "dev" for u in rest[:k]} | {u: "train" for u in rest[k:]}
            | {u: "train" for u in forced})


def batch_shift(G: np.ndarray, pairs) -> np.ndarray:
    """Per gene, the median over `pairs` (index of the first run, index of the re-run) of re-run minus first run.
    `G` is values[array, gene]. Subtracted from every array of the second batch."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no bridged training patient to calibrate the batches with")
    return np.median(np.stack([G[j] - G[i] for i, j in pairs]), axis=0)


def _percentile_summary(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {k: float(np.percentile(v, q)) for k, q in (("p01", 1), ("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99))}


def _counts(values) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------ prepare
def prepare_shared_antiviral_signature(out: Path) -> dict:
    files = download()
    fields, probes, V, series_text = read_series_matrix(files["matrix"])
    records = sample_records(fields)
    n_arrays = len(records)
    for phrase in DESIGN_PHRASES:                      # the constants above are the series record's own words
        assert phrase in series_text, f"the series record no longer says {phrase!r}"
    assert V.shape == (len(probes), n_arrays) and np.isfinite(V).all() and len(set(probes)) == len(probes)
    assert set(fields["platform_id"]) == {PLATFORM} and set(fields["data_row_count"]) == {str(len(probes))}

    # the platform table (probe set -> gene) from the family SOFT file, which lists the same samples
    platform, soft = read_family_soft(files["soft"])
    assert list(soft) == [r["gsm"] for r in records] and set(platform) == set(probes) and len(platform) == len(probes)
    annotation_dates = _counts(row["Annotation Date"] for row in platform.values())

    # arrays -> subjects -> units (no label is used before the contrast is taken)
    batch = np.array([r["batch"] for r in records])
    subject, bridged = subjects_of(records)
    control = np.array([platform[p]["Sequence Type"] == "Control sequence" for p in probes])
    scores = identity_scores(V[~control], batch)
    unit_of = identity_units(subject, scores)
    index = {r["gsm"]: i for i, r in enumerate(records)}
    declared = {s: float(scores[a, b]) for s, (a, b) in bridged.items()}
    confirmed = {s for s, v in declared.items() if v >= IDENTITY_MIN}

    # the subjects of the series against its own record, then the contrast and the held-out batch
    status = {s: records[index[s]]["status"] for s in set(subject)}
    assert _counts(status.values()) == dict(sorted(SERIES_SUBJECTS.items())) and len(status) == 273
    in_contrast = sorted(s for s, v in status.items() if v in STATUS)
    units = sorted({unit_of[s] for s in in_contrast})
    calibrators = sorted(s for s in confirmed if status[s] in STATUS)
    held_out = {unit_of[s] for s in in_contrast if batch[index[s]] == TEST_BATCH}
    assert not held_out & {unit_of[s] for s in in_contrast if batch[index[s]] != TEST_BATCH}, \
        "a unit has patients in both batches: the batch holdout would split a person"
    part_of = split_units(units, test=held_out, train_by_rule={unit_of[s] for s in calibrators})

    # genes: the mean over the probe sets annotated to that gene alone
    genes = gene_probe_sets(platform)
    feats = list(genes)
    assert all(g == g.strip() and not re.search(r"\s", g) for g in feats) and len(set(feats)) == len(feats)
    col = {p: j for j, p in enumerate(probes)}
    G = np.stack([V[[col[p] for p in ps]].mean(axis=0) for ps in genes.values()], axis=1)     # [array, gene]

    # batches: the second onto the scale of the first, by the bridged training patients; then the training scale
    shift = batch_shift(G, [bridged[s] for s in calibrators])
    A = G - np.where(batch == SECOND_BATCH, 1.0, 0.0)[:, None] * shift
    rows = np.array([index[s] for s in in_contrast])
    split = np.array([part_of[unit_of[s]] for s in in_contrast])
    assert all(part_of[unit_of[s]] == "train" for s in calibrators)
    assert (batch[rows[split == "test"]] == TEST_BATCH).all() and not (batch[rows[split != "test"]] == TEST_BATCH).any()
    tr = rows[split == "train"]
    mean, sd = A[tr].mean(axis=0), A[tr].std(axis=0, ddof=1)
    assert (sd > 0).all()                              # no gene is constant over the training items: none is dropped
    X = (A[rows] - mean) / sd
    y = np.array([STATUS[status[s]] for s in in_contrast], dtype=np.int64)
    unit = np.array([unit_of[s] for s in in_contrast])

    # label-blind quality of every array: the 3'/5' ratio of the GAPDH and ACTB control probe sets (log2)
    q = {name: V[col[f"AFFX-{p}_3_at"]] - V[col[f"AFFX-{p}_5_at"]] for name, p in
         (("gapdh", "HUMGAPDH/M33197"), ("actb", "HSAC07/X00351"))}
    over = np.log2(3.0)                                # the manufacturer's guidance: a 3'/5' ratio above 3
    projects = sorted({r["lab_project"] for r in records})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    per = {}
    for sp in ("train", "dev", "test"):
        k = split == sp
        r = rows[k]
        project = np.array([records[i]["lab_project"] for i in r])
        np.savez_compressed(out / f"{sp}.npz", X=X[k], y=y[k], unit=unit[k],
                            patient=np.array(in_contrast)[k], batch=batch[r].astype(np.int64), lab_project=project,
                            lab_number=np.array([int(records[i]["lab_number"]) for i in r]),
                            gapdh_3p5p_log2=q["gapdh"][r], actb_3p5p_log2=q["actb"][r])
        per[sp] = {"n": int(k.sum()), "units": int(len(set(unit[k]))), "viral": int(y[k].sum()),
                   "bacterial": int((y[k] == 0).sum()),
                   "units_with_two_patients": int(sum(1 for u in set(unit[k]) if (unit[k] == u).sum() > 1)),
                   "batch": _counts(batch[r]),
                   "lab_project": {p: {"n": int((project == p).sum()), "viral": int(y[k][project == p].sum()),
                                       "bacterial": int((y[k][project == p] == 0).sum())} for p in projects},
                   "arrays_with_gapdh_3p5p_ratio_over_3": int((q["gapdh"][r] > over).sum())}
    sets = {sp: set(unit[split == sp]) for sp in per}
    assert not sets["train"] & sets["dev"] and not sets["train"] & sets["test"] and not sets["dev"] & sets["test"]
    assert int(len(y)) + SERIES_SUBJECTS[NOT_IN_CONTRAST] + len(bridged) == n_arrays
    (out / "features.txt").write_text("\n".join(feats) + "\n")

    symbol = {p: platform[p]["Gene Symbol"] for p in probes}
    multi = {"probe_sets": len(probes), "control": int(control.sum()),
             "no_gene_symbol": int(sum(1 for p, c in zip(probes, control) if not c and not symbol[p].strip())),
             "several_genes": int(sum(1 for p, c in zip(probes, control)
                                      if not c and symbol[p].strip() and one_gene(symbol[p]) is None)),
             "used": int(sum(len(v) for v in genes.values())), "genes": len(genes),
             "genes_by_number_of_probe_sets": _counts(len(v) for v in genes.values())}
    assert multi["control"] + multi["no_gene_symbol"] + multi["several_genes"] + multi["used"] == len(probes)

    return {
        "task": "shared_antiviral_signature", "pid": "CLN-08", "features": feats, "n_features": len(feats),
        "classes": CLASSES, "positive_class": "viral",
        "feature_probe_sets": genes,
        "feature_train_p01_p50_p99": {g: [float(v) for v in np.percentile(X[split == "train"][:, j], (1, 50, 99))]
                                      for j, g in enumerate(feats)},
        "scaling": {"order": "as features", "mean_log2": mean.tolist(), "sd_log2": sd.tolist(),
                    "second_batch_shift_log2": shift.tolist(), "sd_log2_summary": _percentile_summary(sd),
                    "sd_log2_max": float(sd.max()), "fitted_on": "the training items (mean, sd with n - 1) and the "
                    "two runs of the bridged training patients (the shift)"},
        "input": {"value": f"the deposit's value per probe set ({VALUE_DESCRIPTION}; Affymetrix Expression Console), "
                           "as in the series matrix",
                  "gene": "mean over the probe sets whose `Gene Symbol` in the platform table that GEO distributes "
                          "with the series (GPL571; NetAffx annotation of Oct 6, 2014) names that gene and no other; "
                          "control probe sets are not used",
                  "batch": "second-batch arrays (the test split): minus the per-gene median of (re-run - first run) "
                           "over the bridged training patients whose pair the identity screen confirms",
                  "transform": "x = (v - mean) / sd per gene, mean and sd (n - 1) over the training items",
                  "missing": "no value is missing in the deposit"},
        "source": {"name": "Tsalik et al. 2016, Sci Transl Med 8:322ra11 (doi:10.1126/scitranslmed.aad6873; PMC4905578); "
                           f"NCBI GEO {SERIES}, platform {PLATFORM} [HG-U133A_2] Affymetrix Human Genome U133A 2.0 Array",
                   "url": URL, "files": {name: sha for _, name, sha in FILES.values()},
                   "platform_annotation_dates": annotation_dates, "value": VALUE_DESCRIPTION},
        "n_source_records": n_arrays, "n_source_subjects": len(status), "n": int(len(y)),
        "subjects_by_infection_status": _counts(status.values()),
        "arrays_by_batch": _counts(batch), "arrays_by_lab_project": _counts(r["lab_project"] for r in records),
        "split": per, "split_rule": SPLIT_RULE, "holdout": HOLDOUT,
        "unit": "patient: a subject of the deposit (one first-run array); subjects whose arrays the identity screen "
                "attributes to one person or to close relatives are one unit",
        "label": "sample characteristic infection_status: viral = 1, bacterial = 0",
        "left_out": {"subjects adjudicated as non-infectious illness (their first-run arrays)":
                     SERIES_SUBJECTS[NOT_IN_CONTRAST],
                     "second-batch re-runs of the bridged subjects (the same RNA run again; never an item)":
                     len(bridged)},
        "identity_screen": {
            "components_removed": IDENTITY_COMPONENTS, "probe_sets_compared": IDENTITY_PROBE_SETS,
            "threshold": IDENTITY_MIN, "labels_used": False,
            "declared_pairs_not_confirmed": sorted(set(bridged) - confirmed),
            "units_of_several_subjects_in_the_contrast": {u: sorted(s for s in in_contrast if unit_of[s] == u)
                                                          for u in units if sum(unit_of[s] == u for s in in_contrast) > 1}},
        "batch_alignment": {
            "calibrating_patients": calibrators, "train_by_rule": sorted({unit_of[s] for s in calibrators}),
            "shift_log2_summary": _percentile_summary(shift), "shift_log2_mean": float(shift.mean())},
        "probe_sets": multi,
        "not_inputs": ["infection_status", "batch", "replicates", "the lab's project number, array number and sample "
                       "label in the CEL file names", "control probe sets", "age, sex, ethnicity, hospital admission, "
                       "procalcitonin and every other clinical variable (none is deposited per sample)"],
        "seed": SEED}


PREPARE = {"CLN-08": prepare_shared_antiviral_signature}
