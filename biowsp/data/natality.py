"""CLN-11 (NICU admission) and CLN-12 (assisted ventilation over six hours) from antepartum maternal variables.

Source: the NCHS public-use US natality files for 2022, 2023 and 2024 (one fixed-width 1,345-character record per
birth; about 225 MB zipped and 5 GB unzipped per year). The 2023 and 2024 archives use Deflate64, so they are read
through Info-ZIP's `funzip`; completeness is checked against the archive's own member length and CRC32.

Split by year: 2022 train, 2023 dev, 2024 test. A label is known only when its reporting flag is 1 and its value is
Y or N; other records are excluded. Both tasks keep the same label-blind 1% subsample of source rows (a fixed hash
of the year and the 1-based row number, `keep_row`). Inputs: mother's age, pre-pregnancy BMI, prior live births,
prior dead births, prior terminations, pre-pregnancy diabetes and pre-pregnancy hypertension (codebook ranges
applied; anything outside is missing). Encoded with training medians, missingness indicators and z-scores.
"""
from __future__ import annotations

import csv
import hashlib
import io
import shutil
import subprocess
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import fetch, raw
from ._clinical import encode_table
from ._tables import read_csv, write_splits

URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality/"
ARCHIVES = {2022: ("nat2022us.zip", "d0b5c283e695e928c51f94aa55b02ed70c6a319bfb09eb95a994728d48416adc"),
            2023: ("Nat2023us.zip", "4474daab3475af096397e26ed5fdb541b1df59ee9b555fc0b31db84c44d83663"),
            2024: ("Nat2024us.zip", "8ce1c61bc055b3327311985f918db5387ea6a1ed7d34b367afe30f468b92225a")}
SPLIT_BY_YEAR = {2022: "train", 2023: "dev", 2024: "test"}
# The fixed hash salt of the published splits: its exact bytes decide every split.
SUBSAMPLE_SALT = bytes.fromhex("7031312d6e6174616c6974792d73756273616d706c652d7631").decode()
SUBSAMPLE_FRACTION = 0.01
RECORD_WIDTH = 1345
# One-based inclusive positions of the fields used, as in the three annual user guides.
FIELDS = {"DOB_YY": (9, 12), "MAGER": (75, 76), "PRIORLIVE": (171, 172), "PRIORDEAD": (173, 174),
          "PRIORTERM": (175, 176), "BMI": (283, 286), "RF_PDIAB": (313, 313), "RF_PHYPE": (315, 315),
          "F_RF_PDIAB": (319, 319), "F_RF_PHYPER": (321, 321), "AB_AVEN6": (518, 518), "AB_NICU": (519, 519),
          "F_AB_VENT6": (525, 525), "F_AB_NIUC": (526, 526)}
TASKS = {"CLN-11": ("AB_NICU", "F_AB_NIUC", ["no_nicu", "nicu"]),
         "CLN-12": ("AB_AVEN6", "F_AB_VENT6", ["not_ventilated_over_6h", "ventilated_over_6h"])}
INPUTS = ["MAGER", "BMI", "PRIORLIVE", "PRIORDEAD", "PRIORTERM", "RF_PDIAB", "RF_PHYPE"]
COLUMNS = ["row_id", "unit", "group", "split", "target"] + INPUTS


def keep_row(year: int, source_row: int) -> bool:
    """The label-blind subsample: a hash of the year and the 1-based source row only."""
    key = f"{SUBSAMPLE_SALT}:natality:{int(year)}:{int(source_row)}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2 ** 64 < SUBSAMPLE_FRACTION


def label(record: str, field: str, flag: str):
    """1 for Y, 0 for N when the reporting flag is 1; None (unknown) otherwise."""
    val = record[FIELDS[field][0] - 1:FIELDS[field][1]]
    reporting = record[FIELDS[flag][0] - 1:FIELDS[flag][1]]
    return int(val == "Y") if reporting == "1" and val in ("Y", "N") else None


def inputs(raw_fields: dict) -> dict:
    features = {}
    for k, a, b in [("MAGER", 12, 50), ("BMI", 13, 69.9), ("PRIORLIVE", 0, 30), ("PRIORDEAD", 0, 30),
                    ("PRIORTERM", 0, 30)]:
        try:
            v = float(raw_fields[k])
            features[k] = v if a <= v <= b else np.nan
        except ValueError:
            features[k] = np.nan
    for k, flag in [("RF_PDIAB", "F_RF_PDIAB"), ("RF_PHYPE", "F_RF_PHYPER")]:
        features[k] = (int(raw_fields[k] == "Y") if raw_fields[flag] == "1" and raw_fields[k] in ("Y", "N")
                       else np.nan)
    return features


def table_path(task: str, year: int) -> Path:
    return raw("natality", "tables", f"{task.replace('-', '')}_{year}_sampled.csv")


def extract(year: int, archive: Path) -> None:
    """Stream one complete annual archive; write both tasks' subsampled rows (known labels only)."""
    if shutil.which("funzip") is None:
        raise RuntimeError("natality preparation needs Info-ZIP `funzip` (with Deflate64) on PATH")
    with zipfile.ZipFile(archive) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
    if len(members) != 1 or f"Nat{year}PublicUS" not in members[0].filename:
        raise ValueError(f"{archive}: expected exactly one Nat{year}PublicUS member")
    member = members[0]
    buffers = {task: io.StringIO(newline="") for task in TASKS}
    writers = {task: csv.DictWriter(buffers[task], fieldnames=COLUMNS) for task in TASKS}
    for w in writers.values():
        w.writeheader()
    crc = size = rows = 0
    proc = subprocess.Popen(["funzip", str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for line in iter(proc.stdout.readline, b""):
            size += len(line)
            crc = zlib.crc32(line, crc)
            rows += 1
            record = line.rstrip(b"\r\n").decode("ascii")
            if len(record) != RECORD_WIDTH:
                raise ValueError(f"wrong fixed width at row {rows}")
            fields = {k: record[a - 1:b] for k, (a, b) in FIELDS.items()}
            if fields["DOB_YY"] != str(year):
                raise ValueError("birth-year mismatch")
            if not keep_row(year, rows):
                continue
            uid = f"natality:{year}:{rows}"
            features = inputs(fields)
            for task, (field, flag, _) in TASKS.items():
                y = label(record, field, flag)
                if y is not None:
                    writers[task].writerow(dict(row_id=uid, unit=uid, group=uid, split=SPLIT_BY_YEAR[year],
                                                target=y, **features))
        err = proc.stderr.read().decode(errors="replace")
        rc = proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.communicate()
    # funzip may exit nonzero after reading past the member; the member's own length and CRC decide completeness.
    if size != member.file_size or crc != member.CRC:
        raise ValueError(f"{archive}: incomplete or corrupt decompression (rc={rc}, bytes={size}/{member.file_size},"
                         f" crc={crc}/{member.CRC}): {err}")
    for task, buf in buffers.items():
        path = table_path(task, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(buf.getvalue(), newline="")
        tmp.rename(path)


def sampled_table(task: str) -> pd.DataFrame:
    """The task's subsampled rows of the three years, ordered by split then source row."""
    for year, (name, sha) in ARCHIVES.items():
        if not all(table_path(t, year).exists() for t in TASKS):
            extract(year, fetch(URL + name, raw("natality", name), sha))
    dtypes = {c: "float64" for c in INPUTS} | {"row_id": "string", "unit": "string", "group": "string",
                                                "split": "string", "target": "int8"}
    frames = []
    for year in ARCHIVES:
        frame = read_csv(table_path(task, year), dtype=dtypes)
        if not (frame.split == SPLIT_BY_YEAR[year]).all():
            raise ValueError(f"a {year} row is not in the {SPLIT_BY_YEAR[year]} split")
        frame["source_row"] = frame.row_id.str.slice(start=len(f"natality:{year}:")).astype("int64").to_numpy()
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True).sort_values(["split", "source_row"], kind="stable")
    return frame.reset_index(drop=True).drop(columns="source_row")


def _prepare(task: str, out: Path) -> dict:
    parts, names = encode_table(sampled_table(task), INPUTS, regression=False)
    return {"unit": "birth record"} | write_splits(out, parts, names, classes=TASKS[task][2])


def prepare_cln11(out: Path) -> dict:
    return _prepare("CLN-11", out)


def prepare_cln12(out: Path) -> dict:
    return _prepare("CLN-12", out)


PREPARE = {"CLN-11": prepare_cln11, "CLN-12": prepare_cln12}
