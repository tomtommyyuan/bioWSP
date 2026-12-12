The final model is in `weights.py` (SHA-256 prefix `250086336ca3`). It is
candidate 10, selected for the highest observed dev AUROC: **0.9691**.
At score > 0, its dev accuracy is **91.1%**, sensitivity **89.4%**, specificity
**92.8%**, and predicted-positive share **48.3%**.

The model has 21 manually specified filters, with widths from 1 to 12 bases:

- Twelve max-pooled filters recognize a permissive TATAWAWR motif and a
  version with GC-rich flanks, on both strands. Three nested pooling windows
  give stronger support to the expected TATA-to-TSS spacing. On the plus
  strand, core motif starts are searched in [11, 30), [16, 25), and [18, 23),
  with respective coefficients 0.25, 0.15, and 0.10 for each motif version.
  The tightest window corresponds to 27–31 bases upstream of the TSS.
- Four max-pooled filters recognize a weak initiator motif around the TSS,
  with both an exact-position contribution and a one-base tolerance.
- Five mean-pooled filters measure full-window GC and CpG content, GC content
  in bases [0, 12) and [48, 60), and CpG content within the first 60 bases.

Motif weights are natural-log ratios of hand-written base probabilities to
the background probabilities A=0.30, C=0.20, G=0.20, T=0.30. Core TATA filters
have zero bias, GC-flanked TATA filters have bias -0.5, and initiator filters
have bias -1.0. ReLU therefore limits the contribution of poor motif matches.
The GC-flanked variant adds a weak sequence preference without requiring
every promoter to have those flanks.

Strand handling uses the task's specific coordinates. Reversing the first
60 bases maps the minus-strand TSS at position 10 to position 49. A motif
of width w starting at t maps to 60-w-t, and its weights are reverse
complemented. This provides matching positional priors for both orientations.
All intervals above are zero-based and end-exclusive.

The no-promoter logit is zero. The promoter logit adds the pooled motif
responses to:

`8*GC_all + 20*CpG_all + 1.5*GC_left + 1.5*GC_right + 6*CpG_promoter - 7.88`.

GC means count C or G bases. CpG means count exact adjacent CG pairs.
The intercept centers composition at 42% GC and 1% CpG, then subtracts a
decision offset of 3.0. Correctly positioned TATA and initiator matches
provide sequence-specific promoter evidence; local and broader GC/CpG
content provide supporting evidence associated with human promoter regions.
Chromatin is not observed directly.

All ten dev evaluations used 1,000 windows. Results, in execution order:

| Call | Candidate change | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Core TATA, both strands, broad and central windows | 0.7978 | 0.6150 | 0.264 | 0.966 | 14.9% |
| 2 | Add full-window GC/CpG; lower decision offset | 0.9209 | 0.8550 | 0.826 | 0.884 | 47.1% |
| 3 | Add initiator motifs | 0.9235 | 0.8700 | 0.840 | 0.900 | 47.0% |
| 4 | Blend core and GC-flanked TATA motifs | 0.9376 | 0.8660 | 0.810 | 0.922 | 44.4% |
| 5 | Lower TATA activation gates | 0.9471 | 0.8800 | 0.852 | 0.908 | 47.2% |
| 6 | Increase GC/CpG contribution | 0.9517 | 0.8960 | 0.880 | 0.912 | 48.4% |
| 7 | Admit all positive core motif log ratios | 0.9578 | 0.8890 | 0.918 | 0.860 | 52.9% |
| 8 | Add local promoter GC/CpG | 0.9638 | 0.9070 | 0.914 | 0.900 | 50.7% |
| 9 | Add the tightest TATA spacing window | 0.9686 | 0.9130 | 0.900 | 0.926 | 48.7% |
| 10 | Prefer exact TSS alignment for the initiator | **0.9691** | **0.9110** | **0.894** | **0.928** | **48.3%** |

`experiments.md` records each candidate's source hash; corresponding
`candidate_<hash>.py` files preserve the evaluated sources. No sequence
datasets were inspected. No optimizer, gradient step, or regression was
used, including on synthetic inputs. Aggregate dev results guided manual
candidate selection. Hidden-test performance was not measured.

Final validation passed `python3 check.py`: 21 filters, widths 1–12, valid
model output. `python3 run.py synthetic_checks.py` also passed deterministic
construction, strand-symmetry, positional-selectivity, and all-N negative
score checks. `build()` uses only NumPy and fixed constants, with no file,
network, or process access.
