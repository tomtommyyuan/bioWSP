# Hand-set fragment-intensity model (HCD NCE 28, tryptic peptides)

`weights.py` builds a one-hidden-layer model (H = 15, W0 = 0, b = 0). No number was fitted to data. Each one
comes from what is known about how protonated peptides fragment.

## How it works
- **Exact gating.** Every hidden unit gets a weight of −50 on each ion-type and fragment-charge indicator that
  doesn't match it. Exactly one ion-type indicator and one charge indicator are 1 for any ion that can exist, so
  each unit only switches on for its own ion class (y⁺, y²⁺, y³⁺, b⁺, b²⁺, b³⁺, or all y / all b). Inside the gate,
  each unit is a linear "propensity" score clipped at 0.
- **Main units (one per class)**, roughly in units where a mid-sequence y⁺ ion is about 0.55:
  - **y⁺**: base 0.5, a little higher for longer fragments and for peptides ending in Arg. This makes y ions
    dominate, as they do in HCD of tryptic peptides, because the C-terminal K/R holds the proton.
  - **b⁺**: b2 is the strongest (0.39) and the score falls with length. It is raised by basic residues inside
    the b fragment, lowered by extra basic residues in the rest of the peptide, and raised a little for peptides
    ending in Lys, since Lys holds the proton less firmly than Arg.
  - **Multiply charged ions (y²⁺, b²⁺, y³⁺, b³⁺)**: these need a mobile proton. Their scores go up with precursor
    charge and relative fragment length, and with extra basic residues in the fragment (H, missed-cleavage K/R).
    Basic residues on the other side of the bond lower them. At 2+ they are near zero unless the fragment holds an
    extra basic residue. At 3+, y²⁺ ions switch on from about 30% of the peptide length. y³⁺ ions only appear
    from 4+.
- **Cleavage-site effects**, added inside the main units, about 3× weaker for b ions than for y ions:
  - Cleavage before Pro gets a large boost (+0.5 for y).
  - Cleavage after Pro is suppressed.
  - Cleavage after Asp is boosted (the Asp effect), and after Glu or His a little.
  - Gly on either side gives a small penalty.
  - Ile, Val or Leu before the bond gives a small boost.
- **Shape units** (negative output weights):
  - b1 is removed.
  - y1 and y2 are weakened.
  - y(n−1) is weakened, because its partner b1 is rarely formed.
  - At high precursor charge, long fragments move from 1+ to 2+, and from 2+ to 3+ at 4+ and above. The growth
    of 2+ scores with precursor charge is damped beyond 3+.

## Why I expect it to work
The score is a mean cosine per spectrum, so what matters is getting the big peaks right and predicting zero where
there is nothing. The model encodes the main known effects:
- y ions dominate b ions;
- Pro and Asp effects at the cleaved bond;
- b2 is prominent and b1 absent;
- fragment charge follows precursor charge, fragment length and where the basic residues are.

About half of the possible ions get a prediction of 0, which matches the 63% of ions that are not observed.

## What I checked
- `python3 check.py` passes.
- `demo.py` (run with `python3 run.py demo.py`) builds the features for a few made-up peptides and prints the
  top predicted ions. The orderings look chemically sensible.

The model has never been compared with real spectra, so its accuracy is unknown.
