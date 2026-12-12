"""SPA: spatial transcriptomics. What lies under a Visium spot of a tissue section, from the spot's gene expression:
the cortical layer (or white matter) of human prefrontal cortex, and the tissue compartment of a primary breast
cancer. Inputs and model are those of the cell-typing tasks (`cel.py`); test spots come from donors or patients
that are not in the training set.
"""
from __future__ import annotations

from .cel import Expression


class Spot(Expression):
    """A Visium spot's log-normalised expression of every gene (sparse) -> a class."""

    domain, noun, random_max = "SPA", "spots", 3.5


class DlpfcLayer(Spot):
    id, slug, title = "SPA-01", "dlpfc_layer", "DLPFC cortical layer assignment"
    classes = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]
    unit, random_genes = "donor", 1500


class BreastCompartment(Spot):
    id, slug, title = "SPA-04", "breast_histology_compartment", "Breast tissue-compartment typing"
    classes = ["invasive_cancer", "stroma", "lymphocytes"]
    unit, random_genes = "patient", 2000


TASKS = [DlpfcLayer(), BreastCompartment()]
