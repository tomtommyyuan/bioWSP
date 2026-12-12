"""GLY-01: hepatocellular carcinoma (HCC) against liver cirrhosis (LC) from the measured serum N-glycome.

Source: the authors' public repository of the HCC serum N-glycome study (github.com/fubin1999/HCC-N-glycome at
commit 054a9164, Apache-2.0): the MALDI-TOF peak lists of three cohorts (GD1, GD2, SH), the sample metadata and the
serum glycan composition library. Every spectrum is calibrated and searched against the library with GlyHunter
0.1.6 (github.com/fubin1999/glyhunter at commit cb45083b, the authors' annotation tool, imported from its pinned
source archive); the peak Area of each matched composition is the measurement.

Items: one patient's serum sample; label 1 HCC, 0 LC, from the group the authors' metadata records. Healthy
controls, chronic hepatitis B and QC samples are not items, and five fixed low-quality GD1 samples are left out.

Inputs, fitted on the training cohort only and never on a label: the glycans with a positive area in at least half
of the training patients (62); a missing or zero area is imputed with half of that patient's smallest positive
area among them; each patient is divided by its median quotient against the training median profile; log1p;
standardised with the training mean and standard deviation. The authors' own preprocessing (disease-conditioned
selection and ComBat) is not used.

Split: the three cohorts as they are, not resampled: GD1 train, GD2 dev, SH external test.
"""
from __future__ import annotations

import csv
import re
import sys
import tarfile
from pathlib import Path

import numpy as np

from . import fetch, raw
from ._csv import exact_column

SOURCE = "nglycome"
REPOSITORY = "https://raw.githubusercontent.com/fubin1999/HCC-N-glycome/054a9164b1daca1d7be26b7b138d482c3da1a202/"
FILES = {  # path in the repository: sha256
    "data/cohort_GD1/chosen_samples.csv": "d85695c062438c4072132e5ba795cea6e33b2a25a43b17d61fb44e52b69aa3c5",
    "data/cohort_GD1/MALDI_positions.csv": "9a50e101b75b9b1c8bdaa62bb41340b8776faebff4efc13a1f20aa36afe93c99",
    "data/cohort_GD2/maldi_pos_and_group.csv": "83528b6d9db8cade69b02a16f5d7bddeadab285292487a5d1da273687229f49a",
    "data/cohort_SH/maldi_pos_and_group.csv": "a413ea54fd45cf9dc86447cb6833b9a78cc8c44e3c40b28f72464a1b608f672e",
    "data/human_serum_glycans.csv": "d2e1be156299c3177baab814cd3d487d2c76bfe60920cb6f22fd0edb276f7726",
    "data/cohort_GD1/mass_list/plate1.xlsx": "10da10e33ef78987b9af5deabe45b3b6583601b0d733d4f8a370917d84416662",
    "data/cohort_GD1/mass_list/plate2.xlsx": "e7beec878fa5c3a53fa4050a08682b86067c20f8338a74d265dd8bcbf8ca61ba",
    "data/cohort_GD1/mass_list/plate3.xlsx": "e443e35fc2526c5e22471492598002fd25ecf677e53e673f333ffe4d67e3986b",
    "data/cohort_GD1/mass_list/plate4.xlsx": "f74216c75c9ee6baff6db0147e0a086388164daba6189f01543fb421f36ee7a3",
    "data/cohort_GD1/mass_list/plate5.xlsx": "e5317762b7511897c2cdf6d42fb27bee4629cde634d0af55c6af7f3f5eb781b6",
    "data/cohort_GD1/mass_list/plate6.xlsx": "3c392cf8eb9221f39148172bc7f87f624f5f1e401a915a72f78b4430f61f1796",
    "data/cohort_GD1/mass_list/plate7.xlsx": "9ab887d4b72e7e17835ba7284473411c76557cc8ad88c7d5b9b867a9abdc768b",
    "data/cohort_GD1/mass_list/plate8.xlsx": "b533895c2bbfb255f6046e9766fef40bd612a27419350798bd5c6a06c7517980",
    "data/cohort_GD2/mass_list.xlsx": "2d700c760e150700ee5e34fcc153d742191619afe49e4d35be6be700ded78010",
    "data/cohort_SH/mass_list.xlsx": "4a51a2192071a33d9f858745548bd6eec73c6be4642e6f68a68edb0d555a7fd3",
}
GLYHUNTER_COMMIT = "cb45083b2b2b98f16e9943c39df3835289a94c28"
GLYHUNTER = (f"https://codeload.github.com/fubin1999/glyhunter/tar.gz/{GLYHUNTER_COMMIT}", "glyhunter-v0.1.6.tar.gz",
             "10cd2ed6eb06c60e7d176c899fdee2d1a08bbc8284f5e6c176b66b5ede0772f8")

CLASSES = ["lc", "hcc"]
SPLITS = ("train", "dev", "test")
COHORT_OF_SPLIT = {"train": "GD1", "dev": "GD2", "test": "SH"}
GROUPS = {"H": "HC", "M": "CHB", "Y": "LC", "C": "HCC", "QC": "QC"}
FIXED_LOW_QUALITY = {"S231", "S219", "S243", "S194", "S212"}
# The 62 kept compositions in their fixed order (the column order of the extracted table follows pandas' union of
# the per-spectrum indexes, which is not stable across pandas versions; the arrays are permuted into this order).
FEATURES = (
    "Hex(7)HexNAc(6)dHex(1)NeuAc[+13.0316](4)", "Hex(7)HexNAc(6)NeuAc[+13.0316](4)",
    "Hex(7)HexNAc(6)dHex(1)NeuAc[+13.0316](3)", "Hex(7)HexNAc(6)NeuAc[+13.0316](3)",
    "Hex(6)HexNAc(5)dHex(2)NeuAc[+13.0316](3)", "Hex(7)HexNAc(6)dHex(1)NeuAc[+13.0316](2)",
    "Hex(6)HexNAc(6)dHex(1)NeuAc[+13.0316](2)", "Hex(6)HexNAc(5)dHex(1)NeuAc[+13.0316](3)",
    "Hex(7)HexNAc(6)NeuAc[+13.0316](2)", "Hex(6)HexNAc(5)NeuAc[+13.0316](3)",
    "Hex(6)HexNAc(5)dHex(1)NeuAc[+13.0316](2)", "Hex(7)HexNAc(6)NeuAc[+13.0316](1)", "Hex(3)HexNAc(3)dHex(1)",
    "Hex(4)HexNAc(3)", "Hex(6)HexNAc(4)NeuAc[+13.0316](2)", "Hex(6)HexNAc(5)NeuAc[+13.0316](2)", "Hex(5)HexNAc(2)",
    "Hex(3)HexNAc(4)", "Hex(5)HexNAc(5)dHex(1)NeuAc[+13.0316](2)", "Hex(3)HexNAc(3)", "Hex(4)HexNAc(4)",
    "Hex(4)HexNAc(3)dHex(1)", "Hex(5)HexNAc(4)dHex(2)", "Hex(4)HexNAc(5)dHex(1)NeuAc[+13.0316](1)",
    "Hex(6)HexNAc(2)", "Hex(6)HexNAc(5)", "Hex(5)HexNAc(3)", "Hex(4)HexNAc(2)", "Hex(3)HexNAc(4)dHex(1)",
    "Hex(3)HexNAc(5)", "Hex(6)HexNAc(5)dHex(1)NeuAc[+13.0316](1)", "Hex(5)HexNAc(5)NeuAc[+13.0316](2)",
    "Hex(5)HexNAc(4)", "Hex(5)HexNAc(4)dHex(1)NeuAc[+13.0316](2)", "Hex(6)HexNAc(5)NeuAc[+13.0316](1)",
    "Hex(5)HexNAc(3)dHex(1)NeuAc[+13.0316](1)", "Hex(4)HexNAc(3)NeuAc[+13.0316](1)", "Hex(7)HexNAc(2)",
    "Hex(6)HexNAc(3)", "Hex(5)HexNAc(5)NeuAc[+13.0316](1)", "Hex(6)HexNAc(3)dHex(1)NeuAc[+13.0316](1)",
    "Hex(4)HexNAc(4)dHex(1)", "Hex(5)HexNAc(5)dHex(1)NeuAc[+13.0316](1)", "Hex(5)HexNAc(4)NeuAc[+13.0316](2)",
    "Hex(5)HexNAc(5)", "Hex(4)HexNAc(3)dHex(1)NeuAc[+13.0316](1)", "Hex(3)HexNAc(5)dHex(1)",
    "Hex(5)HexNAc(4)dHex(2)NeuAc[+13.0316](1)", "Hex(4)HexNAc(5)", "Hex(4)HexNAc(4)NeuAc[+13.0316](1)",
    "Hex(5)HexNAc(3)NeuAc[+13.0316](1)", "Hex(4)HexNAc(4)dHex(1)NeuAc[+13.0316](1)", "Hex(4)HexNAc(5)dHex(1)",
    "Hex(8)HexNAc(2)", "Hex(5)HexNAc(4)dHex(1)NeuAc[+13.0316](1)", "Hex(5)HexNAc(4)dHex(1)",
    "Hex(4)HexNAc(5)NeuAc[+13.0316](1)", "Hex(6)HexNAc(3)NeuAc[+13.0316](1)", "Hex(5)HexNAc(4)NeuAc[+13.0316](1)",
    "Hex(5)HexNAc(5)dHex(1)", "Hex(9)HexNAc(2)", "Hex(6)HexNAc(6)dHex(1)NeuAc[+13.0316](1)",
)
SPLIT_RULE = ("the three source cohorts, fixed and not resampled: GD1 (the authors' chosen GZ-I subset) is train, "
              "GD2 (GZ-II) is dev, SH is the external test cohort; no patient appears in two cohorts")
MISSING_RULE = ("a missing or zero area is imputed with half of that patient's smallest positive area among the "
                "kept glycans, before the median-quotient scaling; it is never a zero and never a 'not detected' "
                "feature")


def download() -> Path:
    """The repository files under $BIOWSP_RAW/nglycome/hcc/ and the GlyHunter archive beside them."""
    for path, sha in FILES.items():
        fetch(REPOSITORY + path, raw(SOURCE, "hcc", path), sha)
    url, name, sha = GLYHUNTER
    fetch(url, raw(SOURCE, name), sha)
    return raw(SOURCE)


# ------------------------------------------------------------------------------------------------ extraction
def metadata(root: Path):
    """Every sample of the three cohorts: position, plate, group, cohort, `sample_id` ('<cohort>:<sample>') and
    whether it is in the HCC/LC contrast."""
    import pandas as pd

    data = root / "hcc/data"
    chosen = pd.read_csv(data / "cohort_GD1/chosen_samples.csv")
    pos = pd.read_csv(data / "cohort_GD1/MALDI_positions.csv")
    if chosen["sample"].duplicated().any() or pos["sample"].duplicated().any():
        raise ValueError("Duplicate biological sample IDs in GD1")
    gd1 = pos.merge(chosen, on="sample", how="inner", validate="one_to_one")
    gd1["cohort"] = "GD1"
    parts = [gd1]
    for cohort in ["GD2", "SH"]:
        frame = pd.read_csv(data / f"cohort_{cohort}/maldi_pos_and_group.csv")
        unknown = set(frame["group"]) - set(GROUPS)
        if unknown:
            raise ValueError(f"Unknown disease codes: {unknown}")
        frame["group"] = frame["group"].map(GROUPS)
        frame["cohort"] = cohort
        frame["plate"] = 1
        frame = frame.rename(columns={"maldi_pos": "position"})
        parts.append(frame[["sample", "position", "plate", "group", "cohort"]])
    result = pd.concat(parts, ignore_index=True)
    result["sample_id"] = result["cohort"] + ":" + result["sample"].astype(str)
    # QC aliquots may reuse a sample name; they never become patients.
    biological = result[result["group"] != "QC"]
    if biological["sample_id"].duplicated().any():
        raise ValueError("Repeated patient labels")
    result["fixed_low_quality"] = (result["cohort"] == "GD1") & result["sample"].isin(FIXED_LOW_QUALITY)
    result["eligible_contrast"] = result["group"].isin(["HCC", "LC"]) & ~result["fixed_low_quality"]
    return result


def spectrum_position(name: str) -> str:
    match = re.search(r"_([A-Za-z]+\d+)_\d+$", name)
    if match is None:
        raise ValueError(f"Unknown spectrum position: {name}")
    return match.group(1)


def byonic(comp: str) -> str:
    """A composition of the library ('H5N4F1S2') in GlyHunter's database notation ('Hex(5)HexNAc(4)dHex(1)...')."""
    tokens = re.findall(r"([HNFS])(\d+)", comp)
    if "".join(k + n for k, n in tokens) != comp:
        raise ValueError(f"Unknown glycan composition: {comp}")
    names = {"H": "Hex", "N": "HexNAc", "F": "dHex", "S": "NeuAc"}
    return "".join(f"{names[k]}({n})" for k, n in tokens)


def _glyhunter(root: Path) -> Path:
    """The GlyHunter package, unpacked once from its pinned archive and put on sys.path."""
    vendor = root / "derived" / "vendor"
    package = vendor / f"glyhunter-{GLYHUNTER_COMMIT}"
    if not package.is_dir():
        vendor.mkdir(parents=True, exist_ok=True)
        with tarfile.open(root / GLYHUNTER[1]) as handle:
            handle.extractall(vendor, filter="data")
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    return package


def extract(root: Path, work: Path, meta) -> dict:
    """Annotate every spectrum and write the patient x glycan Area table (`peak_areas.csv`, NaN where a
    composition was not matched) and the labels of its patients (`labels.csv`) into `work`."""
    import pandas as pd

    package = _glyhunter(root)
    from glyhunter.config import load_config
    from glyhunter.database import load_database
    from glyhunter.mass_list import MassList
    from glyhunter.search import search_many

    work.mkdir(parents=True, exist_ok=True)
    cfg = load_config(package / "glyhunter/resources/config.yaml")
    db = work / "serum.byonic"
    compositions = pd.read_csv(root / "hcc/data/human_serum_glycans.csv")["composition"]
    db.write_text("".join(byonic(c) + " %\n" for c in compositions))
    engine = load_database(db, charge_carrier=cfg["charge_carrier"],
                           reducing_end=cfg["reducing_end"], modifications=cfg["modifications"],
                           global_mod_constraints=cfg["global_modification_constraints"])
    matrices, failures, unmatched = [], [], []
    for cohort in ["GD1", "GD2", "SH"]:
        files = ([(i, root / f"hcc/data/cohort_GD1/mass_list/plate{i}.xlsx") for i in range(1, 9)]
                 if cohort == "GD1" else [(1, root / f"hcc/data/cohort_{cohort}/mass_list.xlsx")])
        for plate, filename in files:
            spectra = MassList.from_flex_analysis(filename)
            valid = []
            for spectrum in spectra:
                try:
                    spectrum.calibrate(cfg["calibration_by"], cfg["calibration_tol"])
                except ValueError as error:
                    failures.append({"cohort": cohort, "plate": plate, "spectrum": spectrum.name,
                                     "reason": str(error)})
                    continue
                valid.append(spectrum)
            results = search_many(valid, engine, cfg["mz_tol"], all_candidates=False)
            for name, table in results:
                # the peak Area is the measurement; a composition that is not matched stays NaN
                if table["glycan"].duplicated().any():
                    raise ValueError("Ambiguous repeated glycan annotation")
                position = spectrum_position(name)
                match = meta[(meta.cohort == cohort) & (meta.plate == plate) & (meta.position == position)]
                if len(match) == 0:
                    unmatched.append({"cohort": cohort, "plate": plate, "position": position})
                    continue
                if len(match) != 1:
                    raise ValueError("Position has multiple sample mappings")
                row = match.iloc[0]
                if not row.eligible_contrast:
                    continue
                values = table.set_index("glycan")["area"].astype(float)
                if (values < 0).any() or not np.isfinite(values).all():
                    raise ValueError("Invalid peak area")
                values.name = row.sample_id
                matrices.append(values)
    matrix = pd.DataFrame(matrices)
    if matrix.index.duplicated().any():
        raise ValueError("Repeated patient spectra")
    matrix.index.name = "sample_id"
    matrix.to_csv(work / "peak_areas.csv")
    label = meta[meta.sample_id.isin(matrix.index)][["sample_id", "cohort", "plate", "group"]].copy()
    label["target"] = (label.group == "HCC").astype(int)
    label.to_csv(work / "labels.csv", index=False)
    return {"matrix_shape": list(matrix.shape), "missing_fraction": float(matrix.isna().mean().mean()),
            "calibration_failures": failures, "unmapped_positions": unmatched}


# ------------------------------------------------------------------------------------------------ the inputs
class TrainOnlyMQN:
    """Missingness filter, median-quotient reference and log scaling, fitted on the training cohort only; no label
    is read. Held-out rows are transformed one by one, so one patient cannot change another's features."""

    def fit(self, train) -> "TrainOnlyMQN":
        if len(train) < 2 or (train.dropna(how="all") < 0).any().any():
            raise ValueError("Need nonnegative train areas")
        self.columns = train.columns[((train > 0).mean() >= 0.5)]
        if len(self.columns) == 0:
            raise ValueError("No sufficiently observed training glycans")
        imputed = self._impute(train[self.columns])
        self.reference = imputed.median(axis=0)
        logged = np.log1p(imputed.div(imputed.div(self.reference).median(axis=1), axis=0))
        self.mean = logged.mean()
        self.scale = logged.std(ddof=0).replace(0, 1)
        return self

    @staticmethod
    def _impute(frame):
        if (frame < 0).any().any() or np.isinf(frame.to_numpy()).any():
            raise ValueError("Areas must be nonnegative and finite or missing")
        frame = frame.mask(frame <= 0)
        minimum = frame.min(axis=1)
        if minimum.isna().any():
            raise ValueError("All retained glycans missing for a sample")
        return frame.T.fillna(minimum / 2).T

    def transform(self, frame):
        imputed = self._impute(frame.reindex(columns=self.columns))
        normalized = imputed.div(imputed.div(self.reference).median(axis=1), axis=0)
        return (np.log1p(normalized) - self.mean) / self.scale


def read_areas(path: Path):
    """The Area table as pandas' CSV reader gives it on x86-64 (every float re-parsed from its text)."""
    import pandas as pd

    x = pd.read_csv(path, index_col="sample_id")
    text = pd.read_csv(path, index_col="sample_id", dtype=str)
    for c in x.columns:
        x[c] = exact_column(x[c], text[c])
    return x


def build_arrays(work: Path) -> tuple[dict, list[str], dict]:
    """{split: (X float32, y int64, patient ids)} in the extractor's column order, those columns, and per-split
    counts: the transformer is fitted on GD1, and each cohort is transformed with it."""
    import pandas as pd

    x = read_areas(work / "peak_areas.csv")
    labels = pd.read_csv(work / "labels.csv").set_index("sample_id")
    if x.index.duplicated().any() or labels.index.duplicated().any() or set(x.index) != set(labels.index):
        raise ValueError("One-to-one patient/feature/label match required")
    labels = labels.loc[x.index]
    if not labels.group.isin(["HCC", "LC"]).all() or not (labels.target == labels.group.eq("HCC").astype(int)).all():
        raise ValueError("Disease label mismatch")
    if set(labels.cohort) != {"GD1", "GD2", "SH"}:
        raise ValueError("Unexpected cohort universe")
    for cohort in ["GD1", "GD2", "SH"]:
        if not labels.loc[labels.cohort == cohort].index.str.startswith(cohort + ":").all():
            raise ValueError("Cohort sample namespace mismatch")
    transformer = TrainOnlyMQN().fit(x.loc[labels.cohort == "GD1"])
    arrays, excluded = {}, {}
    for split in SPLITS:
        mask = labels.cohort == COHORT_OF_SPLIT[split]
        rows = x.loc[mask]
        # per-sample QC under the training panel, independent of any prediction
        qc_keep = rows.reindex(columns=transformer.columns).gt(0).sum(axis=1) > 0
        rows = rows.loc[qc_keep]
        features = transformer.transform(rows).to_numpy(dtype=np.float32)
        targets = labels.loc[rows.index, "target"].to_numpy(dtype=np.int64)
        if not np.isfinite(features).all() or set(targets) != {0, 1}:
            raise ValueError("Nonfinite inputs or unsupported binary split")
        arrays[split] = (features, targets, np.asarray(rows.index, dtype=str))
        excluded[split] = int((~qc_keep).sum())
    return arrays, list(transformer.columns), {"excluded": excluded, "reference": len(transformer.reference)}


def _raw_areas(path: Path) -> tuple[list[str], np.ndarray, list[str]]:
    """The extracted patient x glycan Area table read as text: (sample ids, areas, column names)."""
    with path.open() as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    ids = [r[0] for r in body]
    values = np.array([[float(v) if v not in ("", "nan") else np.nan for v in r[1:]] for r in body])
    return ids, values, header[1:]


# ------------------------------------------------------------------------------------------------ preparation
def prepare_serum_nglycome_hcc(out: Path) -> dict:
    root = download()
    work = root / "derived"
    extraction = extract(root, work, metadata(root))
    arrays, produced, fitted = build_arrays(work)
    canonical = list(FEATURES)
    if sorted(produced) != sorted(canonical):
        raise ValueError(f"the kept panel is not the expected one: {sorted(set(produced) ^ set(canonical))}")
    order = [produced.index(f) for f in canonical]

    out.mkdir(parents=True, exist_ok=True)
    split_meta, ids_by_split = {}, {}
    for split in SPLITS:
        X0, y, ids0 = arrays[split]
        X = np.asarray(X0, dtype=np.float32)[:, order]
        ids = np.asarray([str(u) for u in ids0])
        if not np.isfinite(X).all():
            raise ValueError(f"{split}: a feature is not finite")
        if set(np.unique(y).tolist()) - {0, 1} or len(ids) != len(y) or len(set(ids.tolist())) != len(ids):
            raise ValueError(f"{split}: labels must be 0/1 and patient ids unique")
        if not all(i.split(":")[0] == COHORT_OF_SPLIT[split] for i in ids.tolist()):
            raise ValueError(f"{split}: a patient is not from cohort {COHORT_OF_SPLIT[split]}")
        np.savez_compressed(out / f"{split}.npz", X=X, y=y, patient=ids)
        ids_by_split[split] = set(ids.tolist())
        split_meta[split] = {"cohort": COHORT_OF_SPLIT[split], "n": int(len(y)), "positive": int(y.sum()),
                             "negative": int((y == 0).sum()), "patients": int(len(ids_by_split[split]))}
    shared = {f"{a}|{b}": sorted(ids_by_split[a] & ids_by_split[b])
              for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    if any(shared.values()):
        raise ValueError(f"patients in two splits: { {k: v for k, v in shared.items() if v} }")
    (out / "features.txt").write_text("\n".join(canonical) + "\n")

    # training statistics: the measured areas of the training cohort (detection rate, median area where detected)
    # and the percentiles of the transformed training inputs
    ids, areas, columns = _raw_areas(work / "peak_areas.csv")
    train_ids = ids_by_split["train"]
    rows = np.array([i in train_ids for i in ids])
    by_name = {c: areas[rows, j] for j, c in enumerate(columns)}
    train_X = np.asarray(arrays["train"][0], dtype=np.float64)[:, order]
    stats = {}
    for j, f in enumerate(canonical):
        v = by_name[f]
        detected = np.isfinite(v) & (v > 0)
        stats[f] = {"detected_in_train": float(detected.mean()),
                    "train_median_area_where_detected": float(np.median(v[detected])) if detected.any() else None,
                    "train_p01_p50_p99": [float(np.percentile(train_X[:, j], p)) for p in (1, 50, 99)]}
    return {
        "task": "serum_nglycome_hcc", "id": "GLY-01", "domain": "GLY",
        "what": "measured serum N-glycome -> HCC (1) against liver cirrhosis (0); AUROC; one item is one patient",
        "label": {"rule": "the patient's recorded group in the authors' metadata: HCC -> 1, LC -> 0",
                  "classes": CLASSES, "not_in_the_contrast": ["HC", "CHB", "QC"],
                  "never_negative": "a group that is not HCC or LC is not an item at all, and no unmeasured or "
                                    "missing value is a negative"},
        "classes": CLASSES,
        "features": canonical, "n_features": len(canonical),
        "feature_definition": "the measured MALDI peak Area of the named glycan composition after the training-only, "
                              "label-blind filter, imputation, median-quotient scaling, log1p and standardisation",
        "never_inputs": ["the group label", "stage, AFP and every other clinical covariate", "cohort, plate, "
                         "MALDI position and sample id", "the quality-control samples", "every other omics layer"],
        "split": split_meta, "split_rule": SPLIT_RULE,
        "unit": "patient", "missing_rule": MISSING_RULE,
        "preprocessing": {"fitted_on": "GD1 only", "feature_count": len(produced),
                          "kept_of_raw_columns": [len(produced), extraction["matrix_shape"][1]],
                          "raw_missing_fraction": extraction["missing_fraction"],
                          "reference_profile_glycans": fitted["reference"],
                          "authors_combat_reused": False, "authors_disease_conditioned_selection_reused": False},
        "source": {"repository": "https://github.com/fubin1999/HCC-N-glycome",
                   "repository_commit": "054a9164b1daca1d7be26b7b138d482c3da1a202",
                   "glyhunter": "https://github.com/fubin1999/glyhunter", "glyhunter_commit": GLYHUNTER_COMMIT,
                   "files": {**FILES, GLYHUNTER[1]: GLYHUNTER[2]}},
        "excluded": {"fixed_low_quality_sample_ids": sorted(FIXED_LOW_QUALITY),
                     "spectra_positions_not_in_the_chosen_mapping": len(extraction["unmapped_positions"]),
                     "calibration_failures": len(extraction["calibration_failures"]),
                     "all_glycans_missing": fitted["excluded"]},
        "feature_train_stats": stats,
        "feature_train_p01_p50_p99": {f: stats[f]["train_p01_p50_p99"] for f in canonical},
    }


PREPARE = {"GLY-01": prepare_serum_nglycome_hcc}
