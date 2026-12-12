"""MET: metabolomics. A binary label of a biological sample from the measured levels of named metabolites, scored by
the dense family with two class scores.

MET-03 tells a dried blood spot taken one minute after exhaustive exercise from one taken at rest (ST003662), and
MET-08 a stage I lung adenocarcinoma from a benign pulmonary nodule by serum metabolites (Yao et al. 2023); their
inputs are standardized log2 levels. MET-07 (cancer-associated muscle wasting, NMR metabolites), MET-09 (early
gastric cancer, a serum panel, external test cohort) and MET-10 (colorectal cancer against controls and advanced
adenomas, fecal lipids, ST003798) are tables of log1p-transformed, standardized levels.
"""
from __future__ import annotations

from ..families import Dense, Table


class _Log2Profile(Dense):
    """x = (log2(level) - m) / s over the training samples; an unquantified value takes the training median of x."""

    domain = "MET"
    synthetic = Table.synthetic         # uniform between each feature's 1st and 99th training percentile


class ExerciseState(_Log2Profile):
    """165 quantified blood metabolites -> taken one minute after exhaustive exercise or at rest before it."""

    id, slug, title = "MET-03", "exercise_state", "Exercise state (blood metabolites)"
    classes = ["before_exercise", "after_exercise"]
    primary, unit = "auroc", "participant"

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted after exercise {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} samples)")


class _Panel(Table):
    """A table of standardized metabolite levels; one item is one patient or participant."""

    domain = "MET"

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted positive {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} items)")


class MuscleWasting(_Panel):
    """63 NMR metabolites of a cancer patient's sample -> cancer-associated muscle wasting or not."""

    id, slug, title = "MET-07", "cancer_muscle_wasting", "Cancer-associated muscle wasting"
    classes = ["not_wasting", "wasting"]
    primary, unit = "auroc", "patient"


class LungNoduleMalignancy(_Log2Profile):
    """27 named serum metabolites, relative to the batch's reference serum -> adenocarcinoma or benign nodule."""

    id, slug, title = "MET-08", "lung_nodule_malignancy", "Lung nodule malignancy"
    classes = ["benign_nodule", "lung_adenocarcinoma"]
    primary, unit = "auroc", "patient"

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted adenocarcinoma {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} patients)")


class EarlyGastricCancer(_Panel):
    """12 serum metabolites of the source's panel -> early gastric cancer or another study group."""

    id, slug, title = "MET-09", "early_gastric_cancer", "Early gastric cancer"
    classes = ["other", "early_gastric_cancer"]
    primary, unit = "auroc", "participant"


class StoolCrcStatus(_Panel):
    """127 fecal lipid species -> colorectal cancer or control / advanced adenoma."""

    id, slug, title = "MET-10", "stool_crc_status", "Colorectal cancer (fecal lipids)"
    classes = ["ctrl_or_aa", "crc"]
    primary, unit = "auroc", "participant"


TASKS = [ExerciseState(), MuscleWasting(), LungNoduleMalignancy(), EarlyGastricCancer(), StoolCrcStatus()]
