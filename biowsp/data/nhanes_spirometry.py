"""CLN-13: the FEV1 change after a bronchodilator from pre-bronchodilator spirometry (NHANES 2007-2012).

Source: NHANES public-use files of three survey cycles (2007-08 -> train, 2009-10 -> dev, 2011-12 -> test): the
spirometry file (SPX), demographics (DEMO), body measures (BMX), smoking (SMQ) and respiratory health (RDQ).

One item is one adult (18-79) with paired pre- and post-bronchodilator FEV1 whose four FEV1 / FVC quality grades
are all A or B. The target is post minus pre FEV1 in mL (negative changes kept). Inputs: age, sex, height, the
baseline spirometry values, the FEV1/FVC ratio, two smoking answers and past-year wheeze. Survey design columns are
never inputs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import fetch, raw
from ._clinical import csv_roundtrip, encode_table
from ._tables import write_splits

URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}"
CYCLES = [(2007, "E", "train"), (2009, "F", "dev"), (2011, "G", "test")]
SHA256 = {
    "SPX_E.xpt": "88b4012ccd64f3f276f1afe64feddc26705f62891e0fdd3f16ea36d68dcefe03",
    "DEMO_E.xpt": "02b8e97703d04bc99769c751881bece51ac9ba68cf18a2992a45d3bdfb856147",
    "BMX_E.xpt": "b67b50dbd12c9510b49b6348b595b9fd073c422c0c6eac182f90ac57b491a97d",
    "SMQ_E.xpt": "881865ee05f4b2be0c03c761f00ad8e355f2cc5e7d3be41666edef6f3dca5862",
    "RDQ_E.xpt": "91a4e6282738b4c7557a8a5fd64ac342fb6d75870c4f5d71c3550c3041cc709b",
    "SPX_F.xpt": "99477440c27a4b4423a47bf42632a14fca3281545e42937fc42e0523f0abbcfb",
    "DEMO_F.xpt": "78c4d4a6e5eafa9da3bbb24a90d140fef5d8c0cda932a7ff8ee609288d4fae07",
    "BMX_F.xpt": "1fa42e07764037674c3f56e1e76f990e10c32245897597de3d731c57b91d869a",
    "SMQ_F.xpt": "ee85c82ea55046eb7bf491088b5bb9efecbea8aaf66ae8c89123bad23a5f1901",
    "RDQ_F.xpt": "7eb5420422be2f2f8d841f80b42b3996e8bbb2ca4b78f05f1297e82af5b12a5b",
    "SPX_G.xpt": "58177b07ad94a2c005b0c9494cddb82fc94ec8f5c6c13a91b83da035f20770d9",
    "DEMO_G.xpt": "eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d",
    "BMX_G.xpt": "4814bfc3047ed400b9d43d285f8c3ea7c940ac6489404a9b699579715d158ec3",
    "SMQ_G.xpt": "69f2375f036a815082b1e97110e79c505b91e0985c61696f8eaacf94828115dc",
    "RDQ_G.xpt": "ec5212677ee897aa947c7278ba1910c5198bfbcfafae8a672cc0ea16902c0162",
}
INPUTS = ["age_years", "sex_code", "height_cm", "baseline_fev1_ml", "baseline_fvc_ml", "baseline_pef_ml_s",
          "baseline_fef25_75_ml_s", "baseline_fev1_fvc", "ever_100_cigarettes", "current_smoker", "wheeze_past_year"]


def table(folder: Path) -> pd.DataFrame:
    """One row per eligible adult of the three cycles: row_id, unit, group, split, target, inputs, survey design."""
    out, seen = [], set()
    for year, s, split in CYCLES:
        frames = {k: pd.read_sas(folder / f"{k}_{s}.xpt", format="xport", encoding="utf-8")
                  for k in ["SPX", "DEMO", "BMX", "SMQ", "RDQ"]}
        for name, v in frames.items():
            if not v.SEQN.is_unique:
                raise ValueError(f"{name}_{s}: duplicate SEQN")
        x = frames["SPX"]
        for name, cols in [("DEMO", ["RIDAGEYR", "RIAGENDR", "SDMVSTRA", "SDMVPSU", "WTMEC2YR"]),
                           ("BMX", ["BMXHT"]), ("SMQ", ["SMQ020", "SMQ040"]), ("RDQ", ["RDQ070"])]:
            x = x.merge(frames[name][["SEQN"] + cols], on="SEQN", how="left", validate="one_to_one")
        if seen & set(x.SEQN):
            raise ValueError("SEQN crosses cycles")
        seen.update(x.SEQN)
        paired = x[["SPXNFEV1", "SPXBFEV1"]].notna().all(axis=1)
        quality = x[["SPXNQFV1", "SPXNQFVC", "SPXBQFV1", "SPXBQFVC"]].isin(["A", "B"]).all(axis=1)
        adult = x.RIDAGEYR.between(18, 79)
        z = x.loc[paired & quality & adult].copy()
        f = pd.DataFrame({"row_id": ["nhanes:" + str(int(v)) for v in z.SEQN]})
        f["unit"] = f.row_id
        f["group"] = f.row_id
        f["split"] = split
        f["target"] = (z.SPXBFEV1 - z.SPXNFEV1).to_numpy()
        for src, dst in [("RIDAGEYR", "age_years"), ("RIAGENDR", "sex_code"), ("BMXHT", "height_cm"),
                         ("SPXNFEV1", "baseline_fev1_ml"), ("SPXNFVC", "baseline_fvc_ml"),
                         ("SPXNPEF", "baseline_pef_ml_s"), ("SPXNF257", "baseline_fef25_75_ml_s")]:
            f[dst] = z[src].to_numpy()
        f["baseline_fev1_fvc"] = z.SPXNFEV1.to_numpy() / z.SPXNFVC.to_numpy()
        f["ever_100_cigarettes"] = z.SMQ020.map({1: 1., 2: 0.}).to_numpy()
        current = z.SMQ040.map({1: 1., 2: 1., 3: 0.})
        current.loc[z.SMQ020.eq(2)] = 0          # never smoked 100 cigarettes: not a current smoker
        f["current_smoker"] = current.to_numpy()
        f["wheeze_past_year"] = z.RDQ070.map({1: 1., 2: 0.}).to_numpy()
        f["survey_stratum"] = [f"{year}:{int(v)}" for v in z.SDMVSTRA]
        f["survey_psu"] = [f"{year}:{int(st)}:{int(ps)}" for st, ps in zip(z.SDMVSTRA, z.SDMVPSU)]
        f["survey_weight"] = z.WTMEC2YR.to_numpy()
        out.append(f)
    return pd.concat(out, ignore_index=True)


def prepare_cln13(out: Path) -> dict:
    folder = raw("nhanes")
    for year, s, _ in CYCLES:
        for prefix in ["SPX", "DEMO", "BMX", "SMQ", "RDQ"]:
            name = f"{prefix}_{s}.xpt"
            fetch(URL.format(year=year, name=name), folder / name, SHA256[name])
    frame = csv_roundtrip(table(folder))
    frame["target"] = pd.to_numeric(frame.target, errors="raise")
    parts, names = encode_table(frame, INPUTS, regression=True)
    meta = write_splits(out, parts, names, regression=True)
    return {"target": "post- minus pre-bronchodilator FEV1, mL", "unit": "person"} | meta


PREPARE = {"CLN-13": prepare_cln13}
