# Hand-set model: European tag pair -> still r^2 >= 0.8 in African haplotypes?

`weights.py` holds a one-hidden-layer model (H = 32). I wrote every weight by hand and fitted nothing.
The scale constants come from reading the percentile table in TASK.md.

## Main idea: the frequency cap on r^2
For two variants with marginal frequencies p and q, r^2 can be no larger than
`exp(-| |logit p| - |logit q| |)` = `exp(-|logit maf1 - logit maf2|)`. This takes the better of the two phases.
So the African r^2 can only reach 0.8 if the African minor-allele frequencies are within
**ln(1.25) = 0.223 log-odds** of each other. The target r^2 and the target frequencies come from the same
haplotypes, so this is a hard cap and not just a tendency. It is the strongest information the inputs contain.

How the hidden layer computes it:
- It undoes the standardization of `maf_target_*`. My guess is that it is roughly Uniform[0.05, 0.5]: mean 0.275,
  SD 0.13. That guess matches the 1st and 99th percentiles of ±1.67.
- It approximates the log-odds gap as `|m1 - m2| / s(mbar)`, using the straight line `s(m) ~= 0.04 + 0.5 m` in
  place of m(1 - m).
- It builds soft steps (pairs of ReLUs), one for each sign of the difference, at gap thresholds of
  0.04 / 0.09 / 0.15 / 0.20 (small, graded penalties for using up the slack) and 0.25 / 0.30 / 0.40 (large
  penalties). Pairs that break the cap fall to the bottom of the ranking.

## Phase check (4 units)
The MAF-based cap assumes the pair may switch phase, which is not realistic. Suppose a pair is in coupling in
Europe (alt frequencies close together). If its African alt frequencies sit on opposite sides of 0.5
(for example 0.45 and 0.55), the MAFs look identical but the real coupling r^2 cap is only about 0.67. A step on
`|af_target_index - af_target_tag|` catches this case. Its threshold is raised by 3 × the European
`|af difference|`, which switches the check off for pairs that are in repulsion in Europe.

## Linear part (ranking inside the allowed region)
- `log1p_distance_bp`: -0.8. African LD decays much faster than European LD, so distant tags lose r^2.
- `source_r2`: +0.6. Near-perfect European proxies are more likely to share one haplotype everywhere.
- `maf_target_*`: -0.1 each. Variants that are more common in Africa are older and have had more recombination.
- `abs_af_difference_target`: -0.1. `abs_af_shift_*`: -0.05 each. `is_transition_*`: -0.03 each, a weak guess
  that recurrent CpG mutation slightly erodes LD.

## Why I expect it to work, and the risks
The frequency cap should rule out a large share of the not-retained pairs with near certainty. Distance and
European r^2 should then order the rest sensibly. Only the ranking matters for AUPRC, so the bias is left at zero.

These checks were run:
- `python3 check.py` passes.
- `sanity.py`, run through `run.py`, scores some hand-built frequency pairs. Its results match the cap: pairs
  past 0.223 drop to about -6 or lower, and pairs well inside it stay near 0.

Risks:
- The standardization constants are guesses. If they are off by about 10%, the cap thresholds move by about
  the same amount.
- The straight line used for m(1 - m) is too loose at very low MAF. For example, the pair 0.05 / 0.06, which is
  close to the cap, gets only a mild penalty.
- Coupling pairs near 0.5 whose crossing is very small (for example 0.47 / 0.53) are not caught.
- I could not measure any of the effect sizes, since there is no data.
