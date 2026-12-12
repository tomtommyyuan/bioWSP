# BioWSP: LLM Agents are Strong Weight-space Programmers for Diverse Biomedical ML Tasks

[![arXiv](https://img.shields.io/badge/arXiv-2612.10537-b31b1b.svg)](https://arxiv.org/abs/2612.10537)

Yucheng Yuan<sup>1</sup>, Shuying Cao<sup>5</sup>, Fang Wu<sup>1</sup>, Shuaike Shen<sup>2</sup>,
Jiayuan Zhang<sup>3</sup>, Junhao Zhang<sup>3</sup>, Ruoan Cao<sup>3</sup>, Yuanbo Pang<sup>7</sup>,
Xiaomin Li<sup>4,6</sup>, Yuchen Wang<sup>1</sup>, Hangrui Bi<sup>3</sup>, Sai Praneeth Karimireddy<sup>5</sup>,
Lei Xing<sup>1</sup>

<sup>1</sup>Stanford University, <sup>2</sup>Carnegie Mellon University, <sup>3</sup>University of Toronto,
<sup>4</sup>Harvard University, <sup>5</sup>University of Southern California, <sup>6</sup>MatrAIx,
<sup>7</sup>University of California, Berkeley

**Can a language model write a working biomedical predictor, weight by weight, from what it knows?**

BioWSP is an agent harness and evaluation suite for *weight-space programming* (WSP). An agent receives a task card
(the inputs, the labels, the metric and a prescribed model family), never sees a training example, and writes a
program that sets every parameter of the model. It may request at most *N* aggregate scores on development data; the
final program is evaluated on hidden test data. The resulting model runs without the LLM.

Across 74 tasks in 24 biomedical domains, models written by LLM agents without training examples or feedback
outperform expert rules in most comparisons and match models trained on dozens to hundreds of labels per class. They
generalize to external datasets without target feedback, and their weights show sparse, interpretable marker and
motif computations.

This repository contains

- **the harness**: one workspace, sandbox, evaluator and scorer behind three agent backends -- Claude Code, Codex
  CLI, and a native Gemini API tool loop;
- **74 tasks in 24 biomedical domains**, from regulatory DNA and single-cell typing to ECG, EEG and clinical
  records: task cards, model families, metrics, and the paper's splits (on Hugging Face, or rebuilt from the
  public sources and checked against published checksums);
- **the 888 programs** written by Claude Opus 5.5 and GPT-6 Astra for the paper (74 tasks x 2 agents x N in
  {0, 10} x 3 runs), with their scores and a command that reproduces them.

## Install

```bash
git clone https://github.com/<org>/biowsp && cd biowsp
pip install -e .              # Python >= 3.11, numpy and scipy; ".[data]" adds what `biowsp prepare` needs
```

## Quick start

```bash
biowsp tasks                                   # list the 74 tasks
biowsp card NUC-01 --budget 10                 # the card the agent receives
biowsp download NUC-01                         # the paper's splits, from Hugging Face (see Data)
ANTHROPIC_API_KEY=... biowsp run NUC-01 --agent claude --budget 10
```

`biowsp run` creates a workspace, runs one agent session in it and scores the final program on the test split:

```
NUC-01_claude_n10_r1: test auroc 0.9941   dev 0.9949   deterministic True   dev evaluations 7   (dev-best #5: test 0.9947)
```

(This is the paper's run `results/programs/NUC-01/claude_n10_r1`; a new session writes a new program.)

Data, workspaces and run state live under `~/.biowsp` (`BIOWSP_HOME`; see `biowsp/config.py`).

## What the agent sees

```
TASK.md        the task card: data description, model family and parameter schema, rules, metric
classes.txt    class names, in output order
features.txt   feature names, in input order (feature-vector tasks)
weights.py     def build(features, classes) -> dict of parameters     (the agent writes this)
check.py       free: build weights.py in the sandbox, validate it, run it on synthetic inputs
run.py         free: run one of the agent's own scripts in the sandbox (no data, no network)
eval_dev.py    at most N times: score weights.py on the dev split (aggregate report only)
```

The agent finishes by leaving its model in `weights.py` and writing `FINAL.md`. Programs run in a sandbox that
blocks file access outside the workspace, network access and subprocesses; fitting is not allowed in any form. The
data, the evaluator and the run state are outside the workspace. After the session the final program is built twice
(it must be deterministic) and scored on the test split; the agent never sees this score.

## Agents

| `--agent` | Harness | API (credential) | Default model |
|---|---|---|---|
| `claude` | Claude Code, headless: `--restricted`, file tools confined to the workspace, Bash limited to the three commands | Anthropic Messages (`ANTHROPIC_API_KEY`) | `claude-opus-5-5` |
| `codex` | Codex CLI in a bubblewrap mount namespace (Linux): workspace-write sandbox, no network, `python3` reaches only the three commands | OpenAI Responses (`OPENAI_API_KEY`) | `gpt-6-astra` |
| `gemini` | built-in function-calling loop: file tools, Check / Run / Eval / Submit, 90 minutes and 128 turns per session | Gemini `generateContent` (`GEMINI_API_KEY`) | `gemini-4-argon` |

The paper's runs used Claude Code 2.1.318 and Codex CLI 0.166.0 with reasoning effort `high`; the Gemini loop
was used for the paper's scaling study. All three backends share the same workspace, commands and evaluator.
Any other agent can work in a workspace too: `biowsp new TASK --budget N` creates one, and `biowsp score RUN_ID`
scores it afterwards.

## Tasks

74 tasks in 24 domains, each with a fixed model family: a dense network `W0 x + b + W2 relu(W1 x + b1)`
(H <= 64) for feature vectors, or a one-layer convolutional network (K <= 64 filters of width <= 32) for DNA, RNA
and protein sequences, with paired (variant effect) and per-residue read-outs. `biowsp tasks` lists them with their
metrics; the cards are in [`biowsp/tasks/cards/`](biowsp/tasks/cards).

<details>
<summary>All tasks by domain</summary>

| Domain | Tasks |
|---|---|
| **NUC** DNA sequence function | NUC-01 Splice donor detection; NUC-02 Splice acceptor detection; NUC-03 Promoter detection (all); NUC-04 TATA promoter detection; NUC-05 TATA-less promoter detection; NUC-06 Enhancer classification; NUC-07 H3K4me3 peak prediction; NUC-08 H3K36me3 peak prediction; NUC-14 CTCF motif-site occupancy (PC-3) |
| **3DG** 3D genome organization | 3DG-01 CTCF chromatin-loop pairing; 3DG-02 Strong chromatin insulation boundaries; 3DG-03 Enhancer-promoter contact |
| **EPI** DNA methylation | EPI-01 Blood methylation age; EPI-02 Smoking from blood methylation; EPI-03 Methylation cell-lineage typing |
| **GEN** Human genetics & recombination | GEN-01 Gene haploinsufficiency; GEN-02 Detected meiotic crossover-event density; GEN-04 Cross-ancestry GWAS replication; GEN-05 Cross-ancestry tag-SNP transfer |
| **VAR** Human variant effects | VAR-01 Splice disruption (MFASS) |
| **RNA** RNA binding | RNA-03 RBFOX2 binding (eCLIP) |
| **PRO** Protein sequence properties | PRO-01 Sec/SPI signal-peptide detection; PRO-02 Intrinsic disorder (CAID2); PRO-05 Protein subcellular localization; PRO-06 Three-state secondary structure (CB513) |
| **PPI** Protein-protein interactions | PPI-02 Protein binding ΔΔG (SKEMPI 2.0) |
| **PRT** Analytical proteomics | PRT-01 Calibrated peptide retention time; PRT-02 Peptide collision cross section; PRT-03 Peptide fragment-ion intensity |
| **MOL** Small-molecule properties | MOL-04 Aqueous solubility (AqSolDB) |
| **GLY** Glycobiology | GLY-01 Hepatocellular carcinoma (N-glycans) |
| **MET** Metabolomics | MET-03 Exercise state (blood metabolites); MET-07 Cancer-associated muscle wasting; MET-08 Lung nodule malignancy; MET-09 Early gastric cancer; MET-10 Colorectal cancer (fecal lipids) |
| **DEV** Developmental genetics | DEV-01 Early mouse knockout lethality |
| **CEL** Single-cell transcriptomics | CEL-01 PBMC typing (10x CITE-seq 10k); CEL-02 PBMC typing (10x CITE-seq 5k); CEL-03 PBMC typing (Hao, 7 populations); CEL-04 PBMC typing (Zheng, 8 populations); CEL-05 PBMC typing (Hao, 16 populations); CEL-06 Pancreatic cell typing (Baron) |
| **CYT** Mass cytometry | CYT-01 Bone-marrow typing (32 markers); CYT-02 Bone-marrow typing (13 markers); CYT-03 BCR/FcR stimulation detection |
| **SPA** Spatial transcriptomics | SPA-01 DLPFC cortical layer assignment; SPA-04 Breast tissue-compartment typing |
| **PAT** Pathology morphometry | PAT-01 Breast-lesion malignancy (WDBC); PAT-03 Nucleus typing (MoNuSAC) |
| **MIC** Microbiome | MIC-01 Colorectal cancer (gut microbiome); MIC-03 Microbiome body-site classification |
| **ECG** Electrocardiography | ECG-01 Heartbeat type (MIT-BIH); ECG-02 Atrial fibrillation (MIT-BIH AFDB); ECG-03 MI-related ECG label (PTB-XL) |
| **EEG** Electroencephalography | EEG-01 Sleep staging (Sleep-EDF); EEG-02 Ictal EEG detection (CHB-MIT); EEG-03 Left/right motor imagery (EEG) |
| **PCG** Phonocardiography | PCG-01 Heart murmur (CirCor DigiScope) |
| **GAI** Gait analysis | GAI-01 Parkinson disease from gait |
| **EX** Exercise physiology | EX-04 Peak oxygen uptake (treadmill) |
| **CLN** Clinical measurements | CLN-01 Diabetes status (BRFSS 2015); CLN-02 Sepsis (PhysioNet 2019); CLN-03 In-hospital mortality (PhysioNet); CLN-04 Elevated liver stiffness (NHANES); CLN-05 Coronary heart disease or MI (BRFSS 2025); CLN-06 Neonatal mortality (0-27 days); CLN-07 Hepatic steatosis (NHANES); CLN-08 Viral vs bacterial respiratory illness; CLN-09 Pathological complete response (I-SPY2); CLN-10 Five-year all-cause mortality (METABRIC); CLN-11 Neonatal intensive care admission; CLN-12 Neonatal assisted ventilation (>6 h); CLN-13 Bronchodilator FEV1 response |

Task IDs are those of the paper.
</details>

**Data.** The splits of the paper are on Hugging Face, at
[tomyuanyucheng/bioWSP](https://huggingface.co/datasets/tomyuanyucheng/bioWSP). The dataset is gated: accept its
terms there, then set `HF_TOKEN` (or run `hf auth login`). `biowsp download TASK ... | --all` fetches the splits
and checks them against [`checksums.json`](biowsp/data/checksums.json). Each task keeps the licence of its sources,
listed on the dataset page. Four tasks whose source terms do not allow sharing derived data (EX-04, MET-03, MET-10,
PRO-01) are not hosted.

`biowsp prepare TASK` rebuilds a task from its public sources instead (raw data are not redistributed): it
downloads them, checks the files against their recorded checksums and builds the splits; `biowsp verify` compares
the result with the published checksums. Notes:

- Most tasks need only `pip install -e ".[data]"`. CYT-01..03, SPA-01 and MIC-01/03 also need R with Bioconductor
  (HDCytoData, spatialLIBD, curatedMetagenomicData); 3DG-03 needs R with Chicago (and a large-memory machine);
  CLN-11/12 need Info-ZIP `funzip` with Deflate64 support; CLN-06 needs `curl`.
- Some sources are large (GEN-04/05, 3DG-01/02, EPI-03, PRT-01..03, CEL-03/05: several to tens of GB).
- Where a host refuses scripted downloads or a source has moved on (e.g. CDC's BRFSS 2025 file for CLN-05, a newer
  UniProt release), the preparation stops and says which file to fetch by hand and where to put it.
- The splits were built on x86-64 Linux. Elsewhere a few float features differ in the last bit (platform `log2`
  and image decoding: MET-03, MET-08, ECG-01/02, PAT-03), and `verify` reports them.

## Reproducing the paper

[`results/`](results) holds every program behind the paper's numbers:

```
results/runs.csv                                   888 runs: task, agent, N, run, test and dev score, cost, time
results/tasks.csv                                  per task: baseline, trained reference, best expert rule, agent means
results/programs/<TASK>/<agent>_n<N>_r<k>/         weights.py and FINAL.md of each run
```

`biowsp download --all && biowsp reproduce` rebuilds every released program and rescores it on the task data; it
prints the per-task means and checks each run against `runs.csv` (`biowsp reproduce TASK ...` for some tasks; the
four tasks that are not on Hugging Face need `biowsp prepare` first).
Re-running an agent produces a different program; the released programs are the artifacts behind the reported
scores.

The paper's scores were computed on x86-64 Linux. Most models' forward passes are plain numpy matrix products, whose
last bits depend on the BLAS library and the CPU; where a model's outputs contain exact ties, that rounding decides
the tie. On Apple silicon (numpy 2.4.6), 870 of the 888 runs reproduce exactly; 18 runs of five tasks differ:
VAR-01 (all 12 runs, at most 2.4e-3 AUPRC: about 1,200 variants per split have a predicted effect of exactly zero
and rounding decides its sign), CEL-06 (one run, 8.8e-4), MIC-01 (two, 9.3e-5), ECG-03 (one, 1.7e-6) and PRO-05
(two, 3.9e-7).

## Repository layout

```
biowsp/
  families.py        task base class and model families (validation, forward pass)
  metrics.py         metrics
  tasks/             the 74 tasks, one module per domain; cards/<ID>.md
  data/              data preparation, one module per source; checksums.json
  harness/           workspace.py, sandbox.py, evaluator.py, score.py; agents/{claude,codex,gemini}.py
  cli.py, reproduce.py
results/             the paper's runs and programs
tests/
```

## Citation

```bibtex
@article{yuan2026biowsp,
  title         = {BioWSP: LLM Agents are Strong Weight-space Programmers for Diverse Biomedical ML Tasks},
  author        = {Yuan, Yucheng and Cao, Shuying and Wu, Fang and Shen, Shuaike and Zhang, Jiayuan and
                   Zhang, Junhao and Cao, Ruoan and Pang, Yuanbo and Li, Xiaomin and Wang, Yuchen and Bi, Hangrui and
                   Karimireddy, Sai Praneeth and Xing, Lei},
  journal       = {arXiv preprint arXiv:2612.10537},
  year          = {2026},
  eprint        = {2612.10537},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.10537}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). The datasets keep their own licenses and terms of use.
