"""MET-08: stage I lung adenocarcinoma against benign pulmonary nodule, from 27 named serum metabolites.

Source: Yao et al. 2023, Nat Commun 14:2339 (doi:10.1038/s41467-023-37875-1, CC BY 4.0): untargeted LC-MS profiles
(HILIC, Orbitrap, both electrospray polarities) of one fasting serum sample per adult. Everything public is in the
article's supplementary workbooks, read here directly: Supplementary Data 1 (raw peak areas, with the injections of a
reference serum in every analytical batch), Supplementary Data 2 (the source's corrected values and the diagnosis of
every sample) and Supplementary Data 3 (how each differential feature was identified).

- Items: one patient, one serum sample. Label: the study's diagnosis (column `Group`): LA = 1, stage I adenocarcinoma
  confirmed by pathology (serum taken before resection); BN = 0, a nodule stable in follow-up CT over 2 to 5 years.
- Split: the source's own partition, no hash. train = the BN and LA patients of the discovery set (Sun Yat-sen
  University Cancer Center, batches 1-6); dev = the internal validation set (same centre, batches 7-9); test = the
  external validation patients of the centre that contributed both classes (batch 10). Healthy controls, QC and
  reference injections, the one-class external centre (batch 8), the outside-laboratory re-measurements and the
  squamous cell carcinomas are left out.
- Inputs: the features that Supplementary Data 1 gives in every cohort used and that the source names (identification
  level 1 or 2-1): exactly the 27 metabolites of the source's published classifier. r = raw peak area / mean raw peak
  area of all reference injections of the sample's batch; x = (log2 r - m) / s, m and s (n - 1) over the training
  patients in whom the metabolite was measured. Not measured (NA in the raw table; a raw value that two or more samples
  of one batch share exactly, the source's fill for a missing peak; a peak the batch's reference injections lost) takes
  the training median of x.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from . import fetch, raw

SOURCE = "lung_nodules"
URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-023-37875-1/MediaObjects/"
FILES = {  # name: (file, sha256)
    "raw": ("41467_2023_37875_MOESM4_ESM.xlsx",           # Supplementary Data 1: raw peak areas, reference injections
            "767949bc7df934468bdb86fe1342fc29d53ad7b13da09053b776501825f16e19"),
    "corrected": ("41467_2023_37875_MOESM5_ESM.xlsx",     # Supplementary Data 2: corrected values, diagnosis
                  "53d065648876404a7ded1c3de3fdfa6bf77d916edffb0824d1358a10e0b849e2"),
    "annotation": ("41467_2023_37875_MOESM6_ESM.xlsx",    # Supplementary Data 3: identification of differential features
                   "6e73c253152228af309f72c06654570db8381afafd3607705d2e2c1a4bfeba5f"),
}
SEED = 0                       # recorded; nothing is drawn
DISCOVERY_RAW = ("discovery(+ESI)", "discovery(-ESI)")
DISCOVERY_CORRECTED = ("Discovery (+ESI)", "Discovery_neg (-ESI)")
VALIDATION = {"internal": "internal validation", "external": "external validation"}  # same sheet names in both workbooks
NOT_USED = {"outside": "external validation_outside lab", "lusc": "LUSC"}            # counted, never an item
RAW_SHEETS = DISCOVERY_RAW + tuple(VALIDATION.values()) + tuple(NOT_USED.values())    # the six data sheets of SD1
ANNOTATION_SHEETS = ("LAvsBN_DF_annotation", "LAvsHC_DF_annotation", "BNvsHC_DF_annotation")
LEVEL = {"1-identified metabolites": "standard", "2-1-putatively annotated compounds": "library"}
POSITIVE, NEGATIVE = "LA", "BN"
TRAIN_BATCHES, DEV_BATCHES, TEST_BATCH = (1, 2, 3, 4, 5, 6), (7, 8, 9), 10
CENTRE = {"train": "Sun Yat-sen University Cancer Center", "dev": "Sun Yat-sen University Cancer Center",
          "test": "First Affiliated Hospital of Sun Yat-sen University"}
ONE_CLASS_CENTRE = "Affiliated Cancer Hospital of Zhengzhou University"
TEST_CENTRE_CLASSES = {"benign_nodule": 48, "lung_adenocarcinoma": 39}   # the article's Methods, for the test centre
REFERENCE_FLOOR_LOG2 = -6.0    # a batch whose reference injections give less than 1/64 of the training batches' signal
                               # for a metabolite did not measure it (fixed from the reference injections alone)
MIN_TRAIN_MEASURED = 5         # a metabolite measured in fewer training patients has no usable scale
SAMPLE = re.compile(r"batch(\d+)_(S\d{3}|VS\d{3}|P\d{2}|LUSC\d{2}|QC_\d{2}|Ref\d{2})")
FEATURE = re.compile(r"(\d+\.\d+)_(\d+(?:\.\d+)?)_([pn])")           # m/z of the ion, retention time (min), polarity
SPLIT_RULE = ("the source's official partition, kept as it is; no hash is drawn. train = the benign-nodule and "
              "adenocarcinoma patients of the discovery set (Sun Yat-sen University Cancer Center, analytical batches "
              "1-6); dev = the internal validation set (the same centre, set apart at random by the source, batches "
              "7-9); test = the patients of the external validation set from the centre that contributed both classes "
              "(First Affiliated Hospital of Sun Yat-sen University, batch 10)")


def _raw(*parts: str) -> Path:
    return raw(SOURCE, *parts)


def download() -> dict[str, Path]:
    """The three supplementary workbooks the preparation reads, checked against their sha256."""
    return {k: fetch(URL + name, _raw(name), sha) for k, (name, sha) in FILES.items()}


# ------------------------------------------------------------------------------------------------ helpers
def _token(name: str) -> str:
    """A metabolite name as one token of features.txt: whitespace inside the name becomes '_'."""
    return re.sub(r"\s+", "_", str(name).strip())


def _none(v):
    """A table cell as JSON: None for an empty cell, NaN or the literal NA."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "NA", "nan"):
        return None
    return v.item() if isinstance(v, np.generic) else v


def _standardise(L: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """log2 values (items, metabolites), NaN where not measured -> (X of the kept metabolites, which are kept, the
    training-fitted constants of every metabolite). Mean, SD (n - 1) and median are over the training items in which
    the metabolite was measured; a missing value takes the training median."""
    Ltr = L[train]
    n = (~np.isnan(Ltr)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # a metabolite never measured in training
        mean, med = np.nanmean(Ltr, axis=0), np.nanmedian(Ltr, axis=0)
        sd = np.where(n >= 2, np.nanstd(Ltr, axis=0, ddof=1), np.nan)
    keep = (n >= MIN_TRAIN_MEASURED) & (sd > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        Z, fill = (L - mean) / sd, (med - mean) / sd
    X = np.where(np.isnan(Z), fill, Z)[:, keep]
    assert np.isfinite(X).all()
    return X, keep, {"n": n, "mean": mean, "sd": sd, "median": med, "fill": fill}


def _scaling(tokens: list[str], keep: np.ndarray, c: dict, n_train: int) -> dict:
    j = np.flatnonzero(keep)
    return {t: {"mean_log2": float(c["mean"][i]), "sd_log2": float(c["sd"][i]), "median_log2": float(c["median"][i]),
                "missing_takes_x": float(c["fill"][i]), "n_quantified_train": int(c["n"][i]),
                "share_quantified_train": float(c["n"][i] / n_train)} for t, i in zip(tokens, j)}


def _percentiles(tokens: list[str], Xtr: np.ndarray) -> dict:
    return {t: [float(np.percentile(Xtr[:, i], q)) for q in (1, 50, 99)] for i, t in enumerate(tokens)}


# ------------------------------------------------------------------------------------------------ the workbooks
def _sheet(path, name: str) -> list[tuple]:
    """The rows of one worksheet as tuples of cell values, without the empty columns at the right."""
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [tuple(r) for r in wb[name].iter_rows(values_only=True)]
    finally:
        wb.close()
    width = max((max((i for i, v in enumerate(r) if v is not None), default=-1) for r in rows), default=-1) + 1
    return [tuple(r[:width]) + (None,) * (width - len(r)) for r in rows]


def _number(v) -> float:
    """A cell of an abundance table: a number, or the source's `NA` (no peak) as NaN. Nothing else is accepted."""
    if isinstance(v, str):
        assert v.strip() == "NA", f"an abundance cell that is neither a number nor NA: {v!r}"
        return float("nan")
    assert isinstance(v, (int, float)) and not isinstance(v, bool), f"an abundance cell of type {type(v).__name__}"
    return float(v)


def sample_of(name: str) -> tuple[int, str]:
    """(analytical batch, id) of a sample column: 'batch7_VS001' -> (7, 'VS001')."""
    m = SAMPLE.fullmatch(str(name))
    assert m, f"a sample name of an unknown form: {name!r}"
    return int(m.group(1)), m.group(2)


def kind_of(sample_id: str) -> str:
    """What a sample is, from the form of its id: a patient's serum, a QC injection or a reference-serum injection."""
    return "reference" if sample_id.startswith("Ref") else "qc" if sample_id.startswith("QC_") else "patient"


def read_raw(path) -> dict:
    """Supplementary Data 1: {sheet: {"samples": [column names], "features": [ids], "names": [names or None],
    "area": (features, samples) raw peak areas, NaN where the table says NA}} for its six data sheets: the two
    discovery sheets (every extracted feature) and the four sheets of the 27 panel features (internal and external
    validation, the outside laboratory, the squamous cell carcinomas), which list the same features and names."""
    out = {}
    for sheet in DISCOVERY_RAW:
        rows = _sheet(path, sheet)
        assert str(rows[2][0]).startswith("Features (") and rows[1] == (None,) * len(rows[1]), rows[2][:2]
        samples = [str(c) for c in rows[2][1:]]
        body = [r for r in rows[3:] if r[0] is not None]
        out[sheet] = {"samples": samples, "features": [str(r[0]) for r in body], "names": [None] * len(body),
                      "area": np.array([[_number(v) for v in r[1:]] for r in body])}
    for sheet in RAW_SHEETS[2:]:
        rows = _sheet(path, sheet)
        assert rows[2][:2] == ("Features", "Metabolites"), rows[2][:2]
        samples = [str(c) for c in rows[2][2:]]
        body = [r for r in rows[3:] if r[0] is not None]
        out[sheet] = {"samples": samples, "features": [str(r[0]) for r in body], "names": [str(r[1]) for r in body],
                      "area": np.array([[_number(v) for v in r[2:]] for r in body])}
    for sheet, t in out.items():
        assert len(set(t["samples"])) == len(t["samples"]) and len(set(t["features"])) == len(t["features"]), sheet
        assert t["area"].shape == (len(t["features"]), len(t["samples"])) and all(SAMPLE.fullmatch(s) for s in t["samples"])
        assert np.nanmin(t["area"]) > 0, f"{sheet}: a raw abundance that is not positive"
    assert out[DISCOVERY_RAW[0]]["samples"] == out[DISCOVERY_RAW[1]]["samples"]
    assert not set(out[DISCOVERY_RAW[0]]["features"]) & set(out[DISCOVERY_RAW[1]]["features"])
    first = out[RAW_SHEETS[2]]
    assert all((out[s]["features"], out[s]["names"]) == (first["features"], first["names"]) for s in RAW_SHEETS[3:])
    return out


def read_annotation(path) -> dict:
    """{feature id: how the source identified it} from Supplementary Data 3, which annotates the features that
    differed between two groups of the discovery set. Columns are read by position (the sheets name the same columns
    differently). A feature listed in several sheets carries one identification."""
    out = {}
    for sheet in ANNOTATION_SHEETS:
        rows = _sheet(path, sheet)
        head = [str(c) for c in rows[0][:14]]
        assert head[1:3] == ["Features", "Name"] and head[4:] == ["Chemical standard", "mzCloud", "ChemSpider", "MS2",
                                                                 "mzCloud score", "Note", "Class", "HMDB", "KEGG",
                                                                 "Identification level"], head
        for r in rows[1:]:
            if r[1] is None:
                continue
            rec = {"name": str(r[2]).strip(), "adduct": str(r[3]).strip(), "standard": _none(r[4]),
                   "class": _none(r[10]), "hmdb": _none(r[11]),
                   "kegg": None if _none(r[12]) is None else str(r[12]).strip(), "level": str(r[13]).strip()}
            assert out.setdefault(str(r[1]), rec) == rec, f"{r[1]}: two identifications in Supplementary Data 3"
    return out


def panel(raw_tables: dict, ann: dict) -> list[dict]:
    """The inputs, in the order of the source's validation sheets: a feature is an input if Supplementary Data 1 gives
    its raw abundance in both validation sheets and a discovery sheet, and the validation sheets and Supplementary
    Data 3 give it the same compound name, with identification level 1 (authentic standard) or 2-1 (spectral-library
    match with a fragmentation spectrum). No label is read. The features that pass are the source's classifier panel."""
    inner, outer = (raw_tables[s] for s in VALIDATION.values())
    assert (inner["features"], inner["names"]) == (outer["features"], outer["names"]), "the validation sheets differ"
    discovery = {f: sheet for sheet in DISCOVERY_RAW for f in raw_tables[sheet]["features"]}
    out = []
    for f, name in zip(inner["features"], inner["names"]):
        m = FEATURE.fullmatch(f)
        a = ann.get(f)
        if f not in discovery or a is None or a["name"] != name or a["level"] not in LEVEL or not m:
            continue
        assert discovery[f] == DISCOVERY_RAW[0 if m.group(3) == "p" else 1], f
        out.append({"feature": f, "name": name, "token": _token(name), "mz": float(m.group(1)),
                    "rt_min": float(m.group(2)), "polarity": {"p": "positive", "n": "negative"}[m.group(3)],
                    "identity": LEVEL[a["level"]], **a})
    assert len({p["token"] for p in out}) == len(out) and len({p["hmdb"] for p in out}) == len(out)   # one per compound
    return out


def read_patients(path) -> list[dict]:
    """Every row of Supplementary Data 2: sample name, patient id, the source's group, the cohort (the sheet), the
    analytical batch and, for the panel features, the source's corrected relative abundance."""
    blocks = []
    for sheet in DISCOVERY_CORRECTED:
        rows = _sheet(path, sheet)
        assert rows[3][:4] == ("Name", "Patient", "Group", "EGFR"), rows[3][:4]
        blocks.append(([str(c) for c in rows[3][4:]], [r for r in rows[4:] if r[0] is not None]))
    (fp, rp), (fn, rn) = blocks
    assert [r[:3] for r in rp] == [r[:3] for r in rn] and not set(fp) & set(fn), "the two discovery sheets differ"
    out = [{"sample": str(a[0]), "patient": str(a[1]), "group": str(a[2]), "cohort": "discovery",
            "corrected": dict(zip(fp + fn, a[4:] + b[4:]))} for a, b in zip(rp, rn)]
    for cohort, sheet in {**VALIDATION, **NOT_USED}.items():
        rows = _sheet(path, sheet)
        assert rows[2][2] == "Features" and rows[3][:3] == ("Name", "Patient", "Group"), rows[3][:3]
        ids = [str(c) for c in rows[2][3:]]
        out += [{"sample": str(r[0]), "patient": str(r[1]), "group": str(r[2]), "cohort": cohort,
                 "corrected": dict(zip(ids, r[3:]))} for r in rows[4:] if r[0] is not None]
    for r in out:
        r["batch"], sid = sample_of(r["sample"])
        assert sid == r["patient"].replace("batch%d_" % r["batch"], ""), r["sample"]    # a QC row repeats its name as patient
    assert len({r["sample"] for r in out}) == len(out)
    return out


# ------------------------------------------------------------------------------------------------ the measurement
def panel_columns(raw_tables: dict, features: list[str]) -> tuple[dict, dict]:
    """({sample column: its raw abundance of `features`}, {sample column: its sheet}) for every column of the six data
    sheets that is not a reference injection. The two discovery sheets are one table (the same columns; the positive
    and the negative features), and a sample is in one sheet only."""
    values, sheet_of = {}, {}
    disc = {f: (sheet, i) for sheet in DISCOVERY_RAW for i, f in enumerate(raw_tables[sheet]["features"])}
    assert all(f in disc for f in features), "a panel feature is missing from the discovery sheets"
    for j, s in enumerate(raw_tables[DISCOVERY_RAW[0]]["samples"]):
        if kind_of(sample_of(s)[1]) != "reference":
            values[s] = np.array([raw_tables[disc[f][0]]["area"][disc[f][1], j] for f in features])
            sheet_of[s] = "discovery"
    for sheet in RAW_SHEETS[2:]:
        t = raw_tables[sheet]
        rows = [t["features"].index(f) for f in features]
        for j, s in enumerate(t["samples"]):
            if kind_of(sample_of(s)[1]) != "reference":
                assert s not in values, f"{s} is a column of two sheets"
                values[s], sheet_of[s] = t["area"][rows, j], sheet
    return values, sheet_of


def reference_injections(raw_tables: dict, features: list[str]) -> dict:
    """{name of a reference-serum injection: its raw abundance of `features`}. The references of batch 8 are in both
    validation sheets, with the same numbers; the squamous-carcinoma sheet has none, the outside laboratory's
    (batch 11) is not used."""
    out: dict = {}
    for group in (DISCOVERY_RAW, *((s,) for s in VALIDATION.values())):
        at = {f: (sheet, i) for sheet in group for i, f in enumerate(raw_tables[sheet]["features"])}
        assert all(f in at for f in features), f"{group}: a panel feature is missing"
        for j, s in enumerate(raw_tables[group[0]]["samples"]):
            if kind_of(sample_of(s)[1]) == "reference":
                v = np.array([raw_tables[at[f][0]]["area"][at[f][1], j] for f in features])
                assert np.isfinite(v).all(), f"{s}: a reference injection without a value"
                assert np.array_equal(out.setdefault(s, v), v), f"{s}: two sheets give different numbers"
    return out


def batch_reference(injections: dict) -> tuple[dict, dict]:
    """({batch: mean raw abundance of the batch's reference injections, per feature}, {batch: their names}). The mean
    over all of a batch's injections is the source's own divisor for the samples it assigned no single reference."""
    names: dict = {}
    for s in sorted(injections):
        names.setdefault(sample_of(s)[0], []).append(s)
    return {b: np.mean([injections[s] for s in v], axis=0) for b, v in sorted(names.items())}, dict(sorted(names.items()))


def reference_lost(ref: dict) -> dict:
    """{batch: one bool per feature}: true where the batch's reference injections gave less than
    2**REFERENCE_FLOOR_LOG2 of the median reference signal of the training batches."""
    level = np.median([ref[b] for b in TRAIN_BATCHES], axis=0)
    return {b: np.log2(v / level) < REFERENCE_FLOOR_LOG2 for b, v in ref.items()}


def fills(area: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """Which cells of (features, samples) raw abundances are fills: a value that two or more samples of one batch
    share exactly. A fill that occurs once in its batch cannot be told from a low measurement and stays one."""
    out = np.zeros(area.shape, dtype=bool)
    for b in np.unique(batch):
        k = np.flatnonzero(batch == b)
        for i in range(area.shape[0]):
            v = area[i, k]
            u, inv, n = np.unique(v, return_inverse=True, return_counts=True)
            out[i, k] = (n[inv] > 1) & np.isfinite(v)
    return out


def measurement(raw_tables: dict, features: list[str]) -> dict:
    """For every sample column that is not a reference injection: its raw abundance of `features` and its sheet, which
    of its cells are fills (over every column of its batch); the reference injections, the batch references and the
    peaks a batch lost."""
    area, sheet_of = panel_columns(raw_tables, features)
    order = list(area)
    batch_of = np.array([sample_of(s)[0] for s in order])
    F = fills(np.stack([area[s] for s in order], axis=1), batch_of)
    injection = reference_injections(raw_tables, features)
    ref, ref_names = batch_reference(injection)
    return {"area": area, "sheet": sheet_of, "batch": dict(zip(order, batch_of.tolist())),
            "fill": {s: F[:, j] for j, s in enumerate(order)}, "injection": injection, "ref": ref,
            "ref_names": ref_names, "lost": reference_lost(ref)}


def log2_ratio(m: dict, samples) -> np.ndarray:
    """(samples, features) log2(raw abundance / mean of the batch's reference injections), NaN where not measured."""
    out = []
    for s in samples:
        b = m["batch"][s]
        r = m["area"][s] / m["ref"][b]
        bad = ~np.isfinite(r) | m["fill"][s] | m["lost"][b]
        out.append(np.where(bad, np.nan, np.log2(np.where(bad, 1.0, r))))
    return np.stack(out)


# ------------------------------------------------------------------------------------------------ prepare
def prepare_lung_nodule_malignancy(out: Path) -> dict:
    p = download()
    raw_tables, ann = read_raw(p["raw"]), read_annotation(p["annotation"])
    pan = panel(raw_tables, ann)
    ids, tokens = ([f[k] for f in pan] for k in ("feature", "token"))
    assert len(pan) == 27 == len(raw_tables[VALIDATION["internal"]]["features"])

    # every sample column of the six data sheets that is not a reference injection (the left-out samples of a batch
    # count for the fills), the batch references and the peaks a batch lost
    assert all(raw_tables[s]["features"] == ids for s in RAW_SHEETS[2:])
    mm = measurement(raw_tables, ids)
    area, fill, ref, ref_names, lost = (mm[k] for k in ("area", "fill", "ref", "ref_names", "lost"))
    cohort_of_sheet = {"discovery": "discovery", **{v: k for k, v in {**VALIDATION, **NOT_USED}.items()}}
    column = {s: cohort_of_sheet[v] for s, v in mm["sheet"].items()}
    assert sorted(ref) == list(range(1, 11)) and not any(lost[b].any() for b in TRAIN_BATCHES)

    # patients, diagnosis and the source's corrected values
    rows = read_patients(p["corrected"])
    by = {c: [r for r in rows if r["cohort"] == c] for c in ("discovery", "internal", "external", "outside", "lusc")}
    count = lambda rr, g: sum(r["group"] == g for r in rr)                                               # noqa: E731
    disc = by["discovery"]
    assert (len(disc), count(disc, "HC"), count(disc, "BN"), count(disc, "LA"), count(disc, "QC")) == (529, 174, 170, 136, 49)
    assert (len(by["internal"]), count(by["internal"], "BN"), count(by["internal"], "LA")) == (104, 74, 30)
    assert (len(by["external"]), len(by["outside"]), len(by["lusc"])) == (111, 40, 16)
    assert {r["batch"] for r in disc} == set(TRAIN_BATCHES) and {r["batch"] for r in by["internal"]} == set(DEV_BATCHES)
    # the external set by centre: 48 benign and 39 adenocarcinoma of the two-class centre (ids P.., batch 10) and 24
    # adenocarcinoma of the one-class centre (ids VS105-VS128, run in batch 8)
    ext10 = [r for r in by["external"] if r["batch"] == TEST_BATCH]
    ext8 = [r for r in by["external"] if r["batch"] != TEST_BATCH]
    assert all(re.fullmatch(r"P\d{2}", r["patient"]) for r in ext10) and {r["batch"] for r in ext8} == {8}
    assert sorted(r["patient"] for r in ext8) == [f"VS{i}" for i in range(105, 129)]
    assert (count(ext10, NEGATIVE), count(ext10, POSITIVE)) == tuple(TEST_CENTRE_CLASSES.values()) and len(ext10) == 87, \
        "batch 10 is not the two-class centre"
    assert (len(ext8), count(ext8, "LA")) == (24, 24), "the batch-8 external patients are not the one-class centre"
    assert {r["patient"] for r in by["outside"]} <= {r["patient"] for r in ext10}
    assert {r["group"] for r in by["lusc"]} == {"LUSC"}
    used = ([("train", r) for r in by["discovery"] if r["group"] in (NEGATIVE, POSITIVE)]
            + [("dev", r) for r in by["internal"]] + [("test", r) for r in ext10])
    assert all(r["group"] in (NEGATIVE, POSITIVE) and column[r["sample"]] == r["cohort"] for _, r in used)
    split = np.array([s for s, _ in used])
    sample = np.array([r["sample"] for _, r in used])
    patient = np.array([r["patient"] for _, r in used])
    batch = np.array([r["batch"] for _, r in used])
    y = np.array([int(r["group"] == POSITIVE) for _, r in used])
    assert len(set(patient)) == len(patient) == 497
    corrected = np.array([[float(r["corrected"][f]) for f in ids] for _, r in used])
    assert np.isfinite(corrected).all() and corrected.min() > 0

    # the inputs: r = raw / mean of the batch's reference injections; log2; NaN where not measured; standardised
    assert all(mm["batch"][s] == b for s, b in zip(sample, batch))
    L = log2_ratio(mm, sample)
    na = np.stack([np.isnan(area[s]) for s in sample])
    filled = np.stack([fill[s] for s in sample])
    no_ref = np.stack([lost[b] for b in batch])
    assert not (na & filled).any() and np.array_equal(np.isnan(L), na | filled | no_ref)
    X, keep, const = _standardise(L, split == "train")
    assert keep.all() and X.shape == (497, 27), "a panel metabolite has no usable training scale"
    measured = ~np.isnan(L)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    per = {}
    for s in ("train", "dev", "test"):
        k = split == s
        np.savez_compressed(out / f"{s}.npz", X=X[k], y=y[k].astype(np.int64), patient=patient[k], sample=sample[k],
                            batch=batch[k], quantified=measured[k], source_corrected=corrected[k])
        per[s] = {"n": int(k.sum()), "units": int(len(set(patient[k]))), "positive": int(y[k].sum()),
                  "centre": CENTRE[s], "share_of_values_not_measured": float(1 - measured[k].mean()),
                  "not_measured": {"NA_in_the_raw_table": int(na[k].sum()),
                                   "fill_shared_within_a_batch": int(filled[k].sum()),
                                   "reference_lost_in_the_batch": int((no_ref[k] & ~filled[k] & ~na[k]).sum())},
                  "batch": {str(b): {"n": int((k & (batch == b)).sum()), "positive": int(y[k & (batch == b)].sum())}
                            for b in sorted(set(batch[k]))}}
    assert not set(patient[split == "train"]) & set(patient[split != "train"])
    assert not set(patient[split == "dev"]) & set(patient[split == "test"])
    (out / "features.txt").write_text("\n".join(tokens) + "\n")

    table = {t: {"name": f["name"], "feature": f["feature"], "polarity": f["polarity"], "mz": f["mz"], "rt_min": f["rt_min"],
                 "adduct": f["adduct"], "class": f["class"], "hmdb": f["hmdb"], "kegg": f["kegg"],
                 "identification_level": f["level"], "identity": f["identity"],
                 "confirmed_with_a_standard": f["standard"] == "Full match"} for t, f in zip(tokens, pan)}
    n_tr = int((split == "train").sum())
    return {
        "task": "lung_nodule_malignancy", "features": tokens, "n_features": len(tokens), "feature_table": table,
        "feature_train_p01_p50_p99": _percentiles(tokens, X[split == "train"]),
        "scaling": _scaling(tokens, keep, const, n_tr),
        "input": {"value": "peak area of the metabolite (untargeted LC-MS, HILIC, Orbitrap; arbitrary units) divided by "
                           "the mean peak area of the reference-serum injections of the same analytical batch",
                  "reference": "one serum pool of 100 healthy donors aged 40 to 55, extracted and injected in every batch",
                  "transform": "x = (log2(r) - mean) / sd; mean and sd (n - 1) of log2(r) over the training patients in "
                               "whom the metabolite was measured",
                  "missing": "a value that was not measured takes the training median of its x",
                  "not_measured_means": ["NA in the source's raw table",
                                         "a raw abundance shared exactly by two or more samples of one batch (the source's "
                                         "fill), over every sample column of the batch in the six data sheets of "
                                         "Supplementary Data 1 that is not a reference injection",
                                         f"the batch's reference injections gave less than 2**{REFERENCE_FLOOR_LOG2:g} "
                                         "of the training batches' reference signal"],
                  "reference_floor_log2": REFERENCE_FLOOR_LOG2, "min_train_measured": MIN_TRAIN_MEASURED,
                  "reference_injections": ref_names,
                  "reference_lost": {str(b): [t for t, v in zip(tokens, lost[b]) if v]
                                     for b in sorted(ref) if lost[b].any()}},
        "panel": {"rule": "a feature is an input if Supplementary Data 1 gives its raw abundance in the discovery sheets "
                          "and in both validation sheets, and the validation sheets and Supplementary Data 3 give it the "
                          "same compound name with identification level 1 or 2-1",
                  "selected_by_the_source_on": "its discovery set: 136 adenocarcinoma against 170 benign nodules, which "
                                               "are the training split; no dev or test patient took part",
                  "how_the_source_selected": "features that differed between adenocarcinoma and benign nodule (Wilcoxon "
                                             "rank test, FDR < 0.05, fold change > 1.2 or < 0.83): 231; of them named "
                                             "at level 1 or 2-1: 33; of them kept by LASSO logistic regression with "
                                             "ten-fold cross-validation: 27",
                  "inputs": len(pan), "confirmed_with_a_standard": int(sum(f["identity"] == "standard" for f in pan)),
                  "library_match_only": int(sum(f["identity"] == "library" for f in pan))},
        "source": {"name": "Yao et al. 2023, Nat Commun 14:2339 (doi:10.1038/s41467-023-37875-1), \"Metabolomic "
                           "differentiation of benign vs malignant pulmonary nodules with high specificity via "
                           "high-resolution mass spectrometry analysis of patient sera\": Supplementary Data 1 (raw "
                           "peak areas), 2 (corrected values, diagnosis) and 3 (identification)",
                   "url": URL, "files": {name: sha for name, sha in FILES.values()},
                   "license": "CC BY 4.0 (the article's licence statement)"},
        "n_source_records": len(rows), "n": int(len(y)), "split": per, "split_rule": SPLIT_RULE,
        "unit": "patient (column Patient of Supplementary Data 2); one serum sample per patient",
        "label": "column Group of Supplementary Data 2: LA = 1 (stage I lung adenocarcinoma, confirmed by pathology "
                 "after resection; serum taken before surgery), BN = 0 (benign nodule: stable in follow-up CT over 2 to "
                 "5 years; one external case diagnosed by histology)",
        "left_out": {"healthy controls of the discovery set (not part of the contrast)": count(by["discovery"], "HC"),
                     "QC injections of the discovery set (pooled study samples)": count(by["discovery"], "QC"),
                     "external adenocarcinoma patients of the centre that contributed no benign nodule "
                     f"({ONE_CLASS_CENTRE}; run in batch 8)": len(ext8),
                     "re-measurements of test patients in an outside laboratory (batch 11)": len(by["outside"]),
                     "lung squamous cell carcinoma patients (another histology)": len(by["lusc"])},
        "not_inputs": ["the diagnosis and every group label", "the cohort, the centre and the analytical batch",
                       "the EGFR status of the adenocarcinomas", "the unnamed spectral features of the discovery set",
                       "the source's corrected values"],
        "seed": SEED}


PREPARE = {"MET-08": prepare_lung_nodule_malignancy}
