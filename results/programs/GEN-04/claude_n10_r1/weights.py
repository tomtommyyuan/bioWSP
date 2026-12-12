import numpy as np

# Hand-set linear ranking model for "does a European GWAS lead replicate in South Asians".
#
# With N_target (~thousands) far below N_discovery (~hundreds of thousands), the expected
# target Z is roughly |z_d| * sqrt(N_t / N_d) * sqrt(h_t / h_d), i.e. ~0.1-0.2 x |z_d|.
# Passing a per-trait Bonferroni threshold (|z| ~ 4+) therefore needs a discovery Z far in the
# extreme tail, so discovery |Z| is the dominant term.  Expected target Z is also proportional
# to the per-allele effect (|z_t| ~ |beta| sqrt(2 p_t (1-p_t) N_t)), so large-effect leads get
# a smaller extra push from |beta|.
# Target-MAF / target-N / frequency-difference tilts were tried and lowered dev scores, so
# they are left out (with 5 dev positives the differences are mostly noise, so the simplest
# model was kept).

LIN = {
    "abs_z_discovery": 1.0,
    "abs_beta_discovery": 0.5,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("replicated")
    W0 = np.zeros((2, len(features)))
    for f, w in LIN.items():
        W0[pos, idx[f]] = w
    return {"W0": W0, "b": np.zeros(2)}
