"""CLN: clinical measurements. Records of patients, survey respondents and births (health-survey answers, ICU charts,
laboratory panels, birth certificates, tumour protein and expression profiles), scored by the dense family: two
class scores, or one value for the bronchodilator response."""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Dense, Table


class _Binary:
    """Two class scores and AUROC; the dev report names the items and the share predicted positive."""

    domain, primary = "CLN", "auroc"
    noun = "items"                      # what the dev report calls the scored items
    predicted = "predicted positive"    # how it names the share scored positive (None: not reported)

    def report(self, m: dict) -> str:
        share = f"{self.predicted} {100 * m['positive_rate']:.1f}%   " if self.predicted else ""
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   {share}({m['n']:,} {self.noun})")


class _Record(_Binary, Dense):
    """A table of numbers per record, read as float64."""

    def load(self, split: str):
        X, y = super().load(split)
        return X.astype(np.float64), y


class _Panel(_Binary, Table):
    """A binary table task."""

    predicted = None


# ------------------------------------------------------------------------------------------------ CLN-01, CLN-02
class Diabetes(_Record):
    """CLN-01: diabetes or prediabetes from 21 answers of the 2015 BRFSS health survey."""

    id, slug, title = "CLN-01", "diabetes", "Diabetes status (BRFSS 2015)"
    classes, unit, noun = ["no_diabetes", "diabetes"], "respondent", "respondents"

    def synthetic(self) -> np.ndarray:
        rng = np.random.default_rng(1)
        lo = np.array([0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1], dtype=float)
        hi = np.array([1, 1, 1, 98, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 30, 30, 1, 1, 13, 6, 8], dtype=float)
        return np.vstack([lo, hi, np.round(rng.uniform(lo, hi, size=(99, 21)))])


class Sepsis(_Record):
    """CLN-02: hourly sepsis early warning in the ICU (PhysioNet/CinC 2019); items are hours, units patients."""

    id, slug, title = "CLN-02", "sepsis", "Sepsis (PhysioNet 2019)"
    classes, unit, noun = ["no_sepsis", "sepsis"], "patient", "hours"

    def groups(self, split: str):
        with self.npz(split) as z:
            return z["pid"]

    def synthetic(self) -> np.ndarray:
        rng = np.random.default_rng(1)
        normal = np.array([float(v) for v in self.meta["normal_values"].values()])
        X = np.tile(np.concatenate([normal, np.ones(40)]), (101, 1))
        X[1:, :40] = normal * rng.uniform(0.6, 1.5, size=(100, 40))
        X[1:, 40:] = rng.integers(0, 2, size=(100, 40))
        return X


# ------------------------------------------------------------------------------------------------ CLN-03 to CLN-05
class Physionet2012(_Record):
    """CLN-03: in-hospital death from the first 48 h of an ICU stay (PhysioNet/CinC Challenge 2012)."""

    id, slug, title = "CLN-03", "physionet2012", "In-hospital mortality (PhysioNet)"
    classes, unit, noun = ["survivor", "in_hospital_death"], "stay", "stays"

    def synthetic(self) -> np.ndarray:
        # inputs: 11 admission descriptors, then min, max and last of every time series, then one indicator per series
        rng = np.random.default_rng(1)
        feats, meta = self.features(), self.meta
        normal = {**meta["normal_values"], **meta["descriptor_missing_values"]}
        base = np.array([float(normal.get(f.rsplit("_", 1)[0], 0.0)) if f.endswith(("min", "max", "last")) else 0.0
                         for f in feats])
        nv = (len(feats) - 11) // 4
        X = np.tile(base, (101, 1))
        X[0, :4] = [65, 1, 170, 80]
        X[0, 7 + 2] = 1                                     # medical ICU
        for i in range(1, 101):
            X[i, :4] = [rng.uniform(18, 90), rng.integers(0, 2), rng.uniform(150, 195), rng.uniform(45, 140)]
            X[i, 7 + rng.integers(0, 4)] = 1
            X[i, 11:11 + 3 * nv] = base[11:11 + 3 * nv] * rng.uniform(0.6, 1.5, 3 * nv)
            X[i, 11 + 3 * nv:] = rng.integers(0, 2, nv)
        return X


class NhanesFib4(_Record):
    """CLN-04: liver stiffness >= 8.0 kPa (FibroScan) from routine blood tests and body measures (NHANES)."""

    id, slug, title = "CLN-04", "nhanes_fib4", "Elevated liver stiffness (NHANES)"
    classes, unit, noun = ["lsm_below_8", "lsm_8_or_more"], "participant", "participants"

    def synthetic(self) -> np.ndarray:
        # inputs: age, male, told diabetes, told borderline diabetes; the measurements; one indicator per measurement
        rng = np.random.default_rng(1)
        normal = np.array([float(r["value_if_missing"]) for r in self.meta["measures"]])
        k = len(normal)
        X = np.zeros((101, 4 + 2 * k))
        X[:, 4:4 + k] = normal
        X[0, :4] = [50, 1, 0, 0]
        for i in range(1, 101):
            X[i, :4] = [rng.integers(18, 81), rng.integers(0, 2), *(rng.permutation([1, 0, 0])[:2])]
            X[i, 4:4 + k] = normal * rng.uniform(0.5, 2.0, k)
            X[i, 4 + k:] = rng.random(k) < 0.05
        return X


class Brfss25(_Record):
    """CLN-05: coronary heart disease or myocardial infarction from 21 answers of the 2025 BRFSS survey."""

    id, slug, title = "CLN-05", "brfss25", "Coronary heart disease or MI (BRFSS 2025)"
    classes, unit, noun = ["no_chd_or_mi", "chd_or_mi"], "respondent", "respondents"

    def synthetic(self) -> np.ndarray:
        rng = np.random.default_rng(1)
        r = self.meta["ranges_min_max"]
        lo = np.array([r[f][0] for f in self.features()])
        hi = np.array([r[f][1] for f in self.features()])
        return np.vstack([lo, hi, np.round(rng.uniform(lo, hi, size=(99, len(lo))))])


# ------------------------------------------------------------------------------------------------ CLN-06 to CLN-09
# CLN-06: the inputs that are numbers, with the grid a synthetic value is rounded to, and the categorical items, by
# their first one-hot column and number of levels. Every other input is a yes/no item.
NEONATAL_NUMBERS = {**dict.fromkeys((
    "mother_age_years", "mother_education", "live_birth_order", "previous_other_pregnancy_outcomes",
    "months_since_last_live_birth", "prenatal_care_start_month", "prenatal_visits", "cigarettes_before_pregnancy",
    "cigarettes_first_trimester", "cigarettes_second_trimester", "cigarettes_third_trimester", "mother_height_inches",
    "weight_gain_pounds", "previous_cesareans_number", "plurality", "set_order", "gestational_age_weeks",
    "birth_weight_grams"), 1.0), "prepregnancy_bmi": 0.1}
NEONATAL_CATEGORIES = {"mother_non_hispanic_white": 7, "presentation_cephalic": 3, "delivery_spontaneous_vaginal": 4,
                       "attendant_md": 5, "payment_medicaid": 4, "birthplace_hospital": 7}


class NeonatalMortality(_Record):
    """CLN-06: death at 0 to 27 days of age from what the birth certificate records by delivery (NCHS)."""

    id, slug, title = "CLN-06", "neonatal_mortality", "Neonatal mortality (0-27 days)"
    classes, unit, noun = ["no_neonatal_death", "neonatal_death"], "infant", "births"

    def synthetic(self) -> np.ndarray:
        # a number uniform between its 1st and 99th training percentile (on its grid), a yes/no item a coin flip,
        # one random level of every categorical item
        P, rng = self.meta["feature_train_p01_p50_p99"], np.random.default_rng(1)
        feats = self.features()
        X, j = np.zeros((100, len(feats))), 0
        while j < len(feats):
            f = feats[j]
            if f in NEONATAL_CATEGORIES:
                k = NEONATAL_CATEGORIES[f]
                X[np.arange(100), j + rng.integers(0, k, size=100)] = 1.0
                j += k
                continue
            if f in NEONATAL_NUMBERS:
                lo, _, hi = P[f]
                step = NEONATAL_NUMBERS[f]
                X[:, j] = np.round(rng.uniform(lo, hi, size=100) / step) * step
            else:
                X[:, j] = rng.integers(0, 2, size=100)
            j += 1
        return X

    def metrics(self, out, y) -> dict:
        return super().metrics(out, y) | {"auprc": M.metric("auprc", out, y),
                                          "prevalence": float(np.mean(np.asarray(y) == 1))}

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   AUPRC {m['auprc']:.4f} (a constant score: {m['prevalence']:.4f})   "
                f"sensitivity {m['sensitivity']:.3f}   specificity {m['specificity']:.3f}   "
                f"predicted neonatal death {100 * m['positive_rate']:.2f}%   ({m['n']:,} births)")


class HepaticSteatosis(_Record):
    """CLN-07: median CAP >= 274 dB/m (FibroScan) from routine blood tests and body measures (NHANES)."""

    id, slug, title = "CLN-07", "hepatic_steatosis", "Hepatic steatosis (NHANES)"
    classes, unit, noun = ["cap_below_274", "cap_274_or_more"], "person", "participants"

    def synthetic(self) -> np.ndarray:
        # every measurement uniform between its 1st and 99th training percentile, missing as often as in training
        m, rng = self.meta, np.random.default_rng(1)
        P, k = m["feature_train_p01_p50_p99"], len(m["measures"])
        X = np.zeros((100, 4 + 2 * k))
        X[:, 0] = rng.integers(int(P["age"][0]), int(P["age"][2]) + 1, 100)
        X[:, 1] = rng.integers(0, 2, 100)
        answer = rng.integers(0, 10, 100)                   # told diabetes and told borderline exclude each other
        X[:, 2], X[:, 3] = answer == 0, answer == 1
        for i, row in enumerate(m["measures"]):
            lo, _, hi = P[row["feature"]]
            miss = rng.random(100) < 1.0 - row["measured_train"]
            X[:, 4 + i] = np.where(miss, float(row["value_if_missing"]), rng.uniform(lo, hi, 100))
            X[:, 4 + k + i] = miss
        return X


class SharedAntiviralSignature(_Record):
    """CLN-08: viral (1) or bacterial (0) acute respiratory infection from blood gene expression (GSE63990)."""

    id, slug, title = "CLN-08", "shared_antiviral_signature", "Viral vs bacterial respiratory illness"
    classes, unit, noun, primary = ["bacterial", "viral"], "patient", "patients", "auprc"
    gene_features = True

    def groups(self, split: str):
        with self.npz(split) as z:
            return z["unit"]

    def synthetic(self) -> np.ndarray:
        m = self.meta
        p = np.array([m["feature_train_p01_p50_p99"][g] for g in m["features"]])
        return np.random.default_rng(1).uniform(p[:, 0], p[:, 2], size=(100, len(p)))

    def metrics(self, out, y) -> dict:
        return super().metrics(out, y) | {"auprc": M.metric("auprc", out, y),
                                          "prevalence": float(np.mean(np.asarray(y) == 1))}

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity "
                f"{m['sensitivity']:.3f}   specificity {m['specificity']:.3f}   predicted viral "
                f"{100 * m['positive_rate']:.1f}%   ({m['n']:,} patients, {100 * m['prevalence']:.1f}% viral)")


ISPY2_ARMS = ("Control", "VC", "AMG-386", "MK-2206", "N", "Pembro", "Pertuzumab", "TDM1/P")


class BreastCancerTreatmentResponse(_Record):
    """CLN-09: pathological complete response to neoadjuvant treatment from pretreatment protein arrays (I-SPY2)."""

    id, slug, title = "CLN-09", "breast_cancer_treatment_response", "Pathological complete response (I-SPY2)"
    classes, unit, noun, predicted = ["no_pCR", "pCR"], "patient", "patients", "predicted pCR"

    def synthetic(self) -> np.ndarray:
        # inputs: HR, HER2, one indicator per arm, then the protein endpoints. A random arm, a HER2 status the arm
        # was open to, a random HR status and one of the arm's arrays; an endpoint the array carries is drawn
        # between its 1st and 99th training percentile, one it does not carry holds its fill value
        m = self.meta
        tab, rng = m["feature_table"], np.random.default_rng(1)
        X = np.zeros((100, len(m["features"])))
        f = {name: j for j, name in enumerate(m["features"])}
        endpoints = m["features"][2 + len(ISPY2_ARMS):]
        for i in range(100):
            a = ISPY2_ARMS[rng.integers(len(ISPY2_ARMS))]
            X[i, f[f"arm_{a}"]] = 1.0
            X[i, f["HER2"]] = float(rng.choice(sorted(int(h) for h in tab[f"arm_{a}"]["regimen"])))
            X[i, f["HR"]] = float(rng.integers(2))
            array = rng.choice(tab[f"arm_{a}"]["arrays"])
            for e in endpoints:
                lo, _, hi = tab[e]["measured_train_p01_p50_p99"]
                X[i, f[e]] = rng.uniform(lo, hi) if array in tab[e]["arrays"] else tab[e]["fill"]
        return X


# ------------------------------------------------------------------------------------------------ CLN-10 to CLN-13
class BreastCancer5yrMortality(_Panel):
    """CLN-10: death from any cause within five years of a breast-cancer diagnosis (METABRIC)."""

    id, slug, title = "CLN-10", "breast_cancer_5yr_mortality", "Five-year all-cause mortality (METABRIC)"
    classes, unit, noun = ["alive_at_5y", "died_within_5y"], "person", "people"


class NicuAdmission(_Panel):
    """CLN-11: admission to a neonatal intensive care unit, from antepartum variables alone (NCHS natality)."""

    id, slug, title = "CLN-11", "nicu_admission", "Neonatal intensive care admission"
    classes, unit, noun = ["no_nicu", "nicu"], "birth record", "births"


class NeonatalRespiratorySupport(_Panel):
    """CLN-12: assisted ventilation for more than six hours after birth, from antepartum variables alone."""

    id, slug, title = "CLN-12", "neonatal_respiratory_support", "Neonatal assisted ventilation (>6 h)"
    classes, unit, noun = ["not_ventilated_over_6h", "ventilated_over_6h"], "birth record", "births"


class BronchodilatorFev1Response(Table):
    """CLN-13: the change of FEV1 after a bronchodilator, in mL, from pre-bronchodilator spirometry (NHANES)."""

    id, slug, title = "CLN-13", "bronchodilator_fev1_response", "Bronchodilator FEV1 response"
    domain, classes, head, primary, unit = "CLN", ["fev1_change_ml"], "scalar", "mae", "person"

    def report(self, m: dict) -> str:
        return (f"MAE {m['mae']:.2f} mL   RMSE {m['rmse']:.2f}   R2 {m['r2']:.4f}   "
                f"Spearman {m['spearman']:.4f}   ({m['n']:,} people)")


TASKS = [Diabetes(), Sepsis(), Physionet2012(), NhanesFib4(), Brfss25(), NeonatalMortality(), HepaticSteatosis(),
         SharedAntiviralSignature(), BreastCancerTreatmentResponse(), BreastCancer5yrMortality(), NicuAdmission(),
         NeonatalRespiratorySupport(), BronchodilatorFev1Response()]
