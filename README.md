<h1 align="center">BioWSP</h1>

<p align="center">
  <strong>LLM Agents are Strong Weight-space Programmers for Diverse Biomedical ML Tasks</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/html/2612.10537"><img src="https://img.shields.io/badge/arXiv-2612.10537-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="Read the paper on arXiv"></a>
  <a href="https://huggingface.co/datasets/tomyuanyucheng/bioWSP"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=white" alt="Dataset on Hugging Face"></a>
  <a href="results/programs"><img src="https://img.shields.io/badge/Results-888%20programs-12878B?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Browse all 888 programs"></a>
</p>

<p align="center">
  Yucheng Yuan<sup>1</sup> · Shuying Cao<sup>5</sup> · Fang Wu<sup>1</sup> · Shuaike Shen<sup>2</sup><br>
  Jiayuan Zhang<sup>3</sup> · Junhao Zhang<sup>3</sup> · Ruoan Cao<sup>3</sup> · Yuanbo Pang<sup>7</sup> · Xiaomin Li<sup>4,6</sup><br>
  Yuchen Wang<sup>1</sup> · Hangrui Bi<sup>3</sup> · Sai Praneeth Karimireddy<sup>5</sup> · Lei Xing<sup>1</sup>
</p>

<p align="center">
  <a href="https://arxiv.org/html/2612.10537#S1.F1"><img src="assets/overview.png" width="100%" alt="BioWSP workflow. An agent reads a task card and writes weights.py. A separate evaluator returns up to N aggregate development reports and scores the final model on hidden test data."></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="#tasks-and-data">Tasks and data</a> ·
  <a href="#run-an-agent">Run an agent</a> ·
  <a href="#citation">Citation</a>
</p>

**Can an LLM write a working predictor, weight by weight, without seeing a single training example?**

BioWSP tests this question on **74 tasks across 24 biomedical domains**. An agent reads a task card and writes
a Python function that sets every parameter of a small neural network. It can request up to *N* aggregate
development reports. The evaluator scores the final program on hidden test data. The resulting model runs
without the LLM.

<details>
<summary>Author affiliations</summary>

<sup>1</sup> Stanford University · <sup>2</sup> Carnegie Mellon University · <sup>3</sup> University of Toronto ·
<sup>4</sup> Harvard University · <sup>5</sup> University of Southern California · <sup>6</sup> MatrAIx ·
<sup>7</sup> University of California, Berkeley

</details>

## Quick start

Reproduce all 12 runs of **PAT-01** on the Wisconsin Diagnostic Breast Cancer dataset.
This example downloads a small public archive from UCI. It needs no Hugging Face account or model API key.

Use Python 3.11+ on Linux or macOS. From the root of this repository, install in editable mode so the CLI
can find the released [programs](results/programs/PAT-01) alongside the package.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

biowsp card PAT-01 --budget 0
biowsp prepare PAT-01
biowsp reproduce PAT-01
```

The last line shows the mean test AUROC for each agent and feedback budget.

```text
PAT-01 auroc  claude N=0: 0.9915  claude N=10: 0.9923  codex N=0: 0.9940  codex N=10: 0.9968  reproduced
```

Follow one run from the [task card](biowsp/tasks/cards/PAT-01.md) to the agent's
[weights.py](results/programs/PAT-01/claude_n0_r1/weights.py) and [explanation](results/programs/PAT-01/claude_n0_r1/FINAL.md).

## Results

Without feedback, **Claude Opus 5.5** beat the best expert rule on **41 of 49 tasks** and
**GPT-6 Astra** did so on **45 of 49**. With up to ten development reports, both beat the trivial
baseline on all 74 tasks.

| Task counts from [Table 1](https://arxiv.org/html/2612.10537#S4.T1) | Opus *N*=0 | Opus *N*=10 | Astra *N*=0 | Astra *N*=10 |
|:---|---:|---:|---:|---:|
| Above trivial baseline (74 tasks) | 73 | 74 | 72 | 74 |
| At or above trained reference (74 tasks) | 17 | 24 | 22 | 25 |
| Above best expert rule (49 tasks) | 41 | 48 | 45 | 47 |
| Improved with feedback (74 tasks) | — | 64 | — | 60 |

Each comparison uses the mean test score of three final programs. The [per-task table](results/tasks.csv)
follows [Table S2](https://arxiv.org/html/2612.10537#A1.T2). Its baselines and references are rounded for
display, so use Table 1 for counts involving close scores.

**What you can reproduce.** The release covers the main benchmark, with 74 tasks × 2 agents × 2 budgets × 3 runs.
[`biowsp reproduce`](biowsp/reproduce.py) rebuilds the [888 final programs](results/programs) and checks their
development and test scores against [runs.csv](results/runs.csv). The paper's baseline training, transfer
experiments and scaling study are separate analyses outside this release.

<details>
<summary>Score precision and platform differences</summary>

The CLI prints means to four decimal places and compares each run at an absolute tolerance of `1e-9`.
For the paper's precision, round the mean directly from `runs.csv`. For example, Opus at *N*=0 on
PAT-01 averages 0.991490…, which displays as 0.9915 in the CLI and 0.991 in Table S2.

A mismatch prints `DIFFERS` with the largest absolute difference and returns a nonzero exit code.
The paper used x86-64 Linux. CPU and BLAS rounding can change the ordering of tied predictions,
especially on VAR-01. Check the input splits with `biowsp verify VAR-01` before comparing environments.

</details>

## Tasks and data

```bash
biowsp tasks
biowsp tasks --domain ECG
biowsp card ECG-01 --budget 10
```

Each [task card](biowsp/tasks/cards) defines the inputs, output labels, metric and allowed model family.
Feature vectors use a dense network. Sequence tasks use a one-layer convolutional network.
The [model definitions](biowsp/families.py) and [metrics](biowsp/metrics.py) are shared across agents.

<details>
<summary>Browse all 74 task cards by domain</summary>

| Domain | Tasks |
|---|---|
| **NUC** DNA sequence function | [NUC-01](biowsp/tasks/cards/NUC-01.md) Splice donor detection · [NUC-02](biowsp/tasks/cards/NUC-02.md) Splice acceptor detection · [NUC-03](biowsp/tasks/cards/NUC-03.md) Promoter detection (all) · [NUC-04](biowsp/tasks/cards/NUC-04.md) TATA promoter detection · [NUC-05](biowsp/tasks/cards/NUC-05.md) TATA-less promoter detection · [NUC-06](biowsp/tasks/cards/NUC-06.md) Enhancer classification · [NUC-07](biowsp/tasks/cards/NUC-07.md) H3K4me3 peak prediction · [NUC-08](biowsp/tasks/cards/NUC-08.md) H3K36me3 peak prediction · [NUC-14](biowsp/tasks/cards/NUC-14.md) CTCF motif-site occupancy (PC-3) |
| **3DG** 3D genome organization | [3DG-01](biowsp/tasks/cards/3DG-01.md) CTCF chromatin-loop pairing · [3DG-02](biowsp/tasks/cards/3DG-02.md) Strong chromatin insulation boundaries · [3DG-03](biowsp/tasks/cards/3DG-03.md) Enhancer-promoter contact |
| **EPI** DNA methylation | [EPI-01](biowsp/tasks/cards/EPI-01.md) Blood methylation age · [EPI-02](biowsp/tasks/cards/EPI-02.md) Smoking from blood methylation · [EPI-03](biowsp/tasks/cards/EPI-03.md) Methylation cell-lineage typing |
| **GEN** Human genetics & recombination | [GEN-01](biowsp/tasks/cards/GEN-01.md) Gene haploinsufficiency · [GEN-02](biowsp/tasks/cards/GEN-02.md) Detected meiotic crossover-event density · [GEN-04](biowsp/tasks/cards/GEN-04.md) Cross-ancestry GWAS replication · [GEN-05](biowsp/tasks/cards/GEN-05.md) Cross-ancestry tag-SNP transfer |
| **VAR** Human variant effects | [VAR-01](biowsp/tasks/cards/VAR-01.md) Splice disruption (MFASS) |
| **RNA** RNA binding | [RNA-03](biowsp/tasks/cards/RNA-03.md) RBFOX2 binding (eCLIP) |
| **PRO** Protein sequence properties | [PRO-01](biowsp/tasks/cards/PRO-01.md) Sec/SPI signal-peptide detection · [PRO-02](biowsp/tasks/cards/PRO-02.md) Intrinsic disorder (CAID2) · [PRO-05](biowsp/tasks/cards/PRO-05.md) Protein subcellular localization · [PRO-06](biowsp/tasks/cards/PRO-06.md) Three-state secondary structure (CB513) |
| **PPI** Protein-protein interactions | [PPI-02](biowsp/tasks/cards/PPI-02.md) Protein binding ΔΔG (SKEMPI 2.0) |
| **PRT** Analytical proteomics | [PRT-01](biowsp/tasks/cards/PRT-01.md) Calibrated peptide retention time · [PRT-02](biowsp/tasks/cards/PRT-02.md) Peptide collision cross section · [PRT-03](biowsp/tasks/cards/PRT-03.md) Peptide fragment-ion intensity |
| **MOL** Small-molecule properties | [MOL-04](biowsp/tasks/cards/MOL-04.md) Aqueous solubility (AqSolDB) |
| **GLY** Glycobiology | [GLY-01](biowsp/tasks/cards/GLY-01.md) Hepatocellular carcinoma (N-glycans) |
| **MET** Metabolomics | [MET-03](biowsp/tasks/cards/MET-03.md) Exercise state (blood metabolites) · [MET-07](biowsp/tasks/cards/MET-07.md) Cancer-associated muscle wasting · [MET-08](biowsp/tasks/cards/MET-08.md) Lung nodule malignancy · [MET-09](biowsp/tasks/cards/MET-09.md) Early gastric cancer · [MET-10](biowsp/tasks/cards/MET-10.md) Colorectal cancer (fecal lipids) |
| **DEV** Developmental genetics | [DEV-01](biowsp/tasks/cards/DEV-01.md) Early mouse knockout lethality |
| **CEL** Single-cell transcriptomics | [CEL-01](biowsp/tasks/cards/CEL-01.md) PBMC typing (10x CITE-seq 10k) · [CEL-02](biowsp/tasks/cards/CEL-02.md) PBMC typing (10x CITE-seq 5k) · [CEL-03](biowsp/tasks/cards/CEL-03.md) PBMC typing (Hao, 7 populations) · [CEL-04](biowsp/tasks/cards/CEL-04.md) PBMC typing (Zheng, 8 populations) · [CEL-05](biowsp/tasks/cards/CEL-05.md) PBMC typing (Hao, 16 populations) · [CEL-06](biowsp/tasks/cards/CEL-06.md) Pancreatic cell typing (Baron) |
| **CYT** Mass cytometry | [CYT-01](biowsp/tasks/cards/CYT-01.md) Bone-marrow typing (32 markers) · [CYT-02](biowsp/tasks/cards/CYT-02.md) Bone-marrow typing (13 markers) · [CYT-03](biowsp/tasks/cards/CYT-03.md) BCR/FcR stimulation detection |
| **SPA** Spatial transcriptomics | [SPA-01](biowsp/tasks/cards/SPA-01.md) DLPFC cortical layer assignment · [SPA-04](biowsp/tasks/cards/SPA-04.md) Breast tissue-compartment typing |
| **PAT** Pathology morphometry | [PAT-01](biowsp/tasks/cards/PAT-01.md) Breast-lesion malignancy (WDBC) · [PAT-03](biowsp/tasks/cards/PAT-03.md) Nucleus typing (MoNuSAC) |
| **MIC** Microbiome | [MIC-01](biowsp/tasks/cards/MIC-01.md) Colorectal cancer (gut microbiome) · [MIC-03](biowsp/tasks/cards/MIC-03.md) Microbiome body-site classification |
| **ECG** Electrocardiography | [ECG-01](biowsp/tasks/cards/ECG-01.md) Heartbeat type (MIT-BIH) · [ECG-02](biowsp/tasks/cards/ECG-02.md) Atrial fibrillation (MIT-BIH AFDB) · [ECG-03](biowsp/tasks/cards/ECG-03.md) MI-related ECG label (PTB-XL) |
| **EEG** Electroencephalography | [EEG-01](biowsp/tasks/cards/EEG-01.md) Sleep staging (Sleep-EDF) · [EEG-02](biowsp/tasks/cards/EEG-02.md) Ictal EEG detection (CHB-MIT) · [EEG-03](biowsp/tasks/cards/EEG-03.md) Left/right motor imagery (EEG) |
| **PCG** Phonocardiography | [PCG-01](biowsp/tasks/cards/PCG-01.md) Heart murmur (CirCor DigiScope) |
| **GAI** Gait analysis | [GAI-01](biowsp/tasks/cards/GAI-01.md) Parkinson disease from gait |
| **EX** Exercise physiology | [EX-04](biowsp/tasks/cards/EX-04.md) Peak oxygen uptake (treadmill) |
| **CLN** Clinical measurements | [CLN-01](biowsp/tasks/cards/CLN-01.md) Diabetes status (BRFSS 2015) · [CLN-02](biowsp/tasks/cards/CLN-02.md) Sepsis (PhysioNet 2019) · [CLN-03](biowsp/tasks/cards/CLN-03.md) In-hospital mortality (PhysioNet) · [CLN-04](biowsp/tasks/cards/CLN-04.md) Elevated liver stiffness (NHANES) · [CLN-05](biowsp/tasks/cards/CLN-05.md) Coronary heart disease or MI (BRFSS 2025) · [CLN-06](biowsp/tasks/cards/CLN-06.md) Neonatal mortality (0-27 days) · [CLN-07](biowsp/tasks/cards/CLN-07.md) Hepatic steatosis (NHANES) · [CLN-08](biowsp/tasks/cards/CLN-08.md) Viral vs bacterial respiratory illness · [CLN-09](biowsp/tasks/cards/CLN-09.md) Pathological complete response (I-SPY2) · [CLN-10](biowsp/tasks/cards/CLN-10.md) Five-year all-cause mortality (METABRIC) · [CLN-11](biowsp/tasks/cards/CLN-11.md) Neonatal intensive care admission · [CLN-12](biowsp/tasks/cards/CLN-12.md) Neonatal assisted ventilation (>6 h) · [CLN-13](biowsp/tasks/cards/CLN-13.md) Bronchodilator FEV1 response |

</details>

### Download the paper's splits

[Hugging Face](https://huggingface.co/datasets/tomyuanyucheng/bioWSP) hosts **70 tasks in 23 domains**.
Accept the dataset terms, then set `HF_TOKEN` in your shell or sign in with `hf auth login` if you have the
Hugging Face CLI. Both `download` and `prepare` check the splits against the [published checksums](biowsp/data/checksums.json).

```bash
biowsp download CLN-01 CEL-01
biowsp reproduce CLN-01 CEL-01
```

### Reproduce all 74 tasks

Four tasks require local preparation under their source terms. `download --all` skips them.
To rescore all 888 programs, complete both data steps before running `reproduce` without task IDs.

```bash
python -m pip install -e ".[data]"
biowsp download --all
biowsp prepare EX-04 MET-03 MET-10 PRO-01
biowsp verify --all
biowsp reproduce
```

Data and run state default to `~/.biowsp`. Set `BIOWSP_HOME` to move everything, or configure
[individual directories](biowsp/config.py).

<details>
<summary>Rebuilding other tasks from their original sources</summary>

Use `biowsp prepare TASK` for any task. Some sources require manual downloads or several gigabytes of storage.
If a host blocks scripted access or a file has changed, consult the [source module](biowsp/data) for the
expected version. A few floating-point features can differ across platforms.

| Tasks | Additional requirements for source preparation |
|---|---|
| CYT-01, CYT-02, CYT-03 | R and SummarizedExperiment |
| SPA-01 | R with spatialLIBD, ExperimentHub, SpatialExperiment and Matrix |
| MIC-01, MIC-03 | R with curatedMetagenomicData 3.20.0, ExperimentHub, SummarizedExperiment and Matrix |
| 3DG-03 | R with Chicago and data.table, about 75 GB of memory for the source object |
| CLN-06 | `curl` |
| CLN-11, CLN-12 | Info-ZIP `funzip` with Deflate64 support |

</details>

## Run an agent

A new session writes a new program and may incur API charges. After the quick start, set the credential
for your chosen backend. This example gives Claude Code up to ten development reports.

```bash
biowsp run PAT-01 --agent claude --budget 10 --tag r1
```

| Agent | Requirements | Credential | Default model |
|---|---|---|---|
| `claude` | Claude Code CLI | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| `codex` | Codex CLI and bubblewrap on Linux | `OPENAI_API_KEY` | `gpt-6-astra` |
| `gemini` | Built-in tool loop | `GEMINI_API_KEY` | `gemini-4-argon` |

The paper used Claude Code 2.1.318 and Codex CLI 0.166.0 with high reasoning effort.
Gemini was used in the scaling study. Use `--model` to select a model available to your account and
a fresh `--tag` for each repeat. The `--budget` flag limits development reports. Only Claude Code
supports `--max-usd` (default $8).

<details>
<summary>Workspace, evaluator and custom agents</summary>

| File | Purpose |
|---|---|
| `TASK.md`, `classes.txt`, `features.txt` | Task instructions and ordered labels. Dense models also receive feature names. |
| `weights.py`, `FINAL.md` | The agent implements `build(features, classes)` and explains its final model. |
| `check.py`, `run.py` | Validate a build on synthetic inputs or run a local script without using the feedback budget. |
| `eval_dev.py` | Return aggregate metrics up to *N* times. Available only when *N* is positive. |

The [harness](biowsp/harness) keeps task data and run state outside the workspace. It uses subprocesses
and Python audit hooks to limit accidental file, network and process access. Use an isolated environment
for untrusted code. The scorer builds the final program twice to check determinism and scores the first build.
The best development snapshot is a diagnostic. The reported result uses the final program.

For your own agent, create a workspace and score it after the agent writes its files.

```bash
biowsp new PAT-01 --budget 0 --tag custom
# Let the agent work in the printed workspace.
biowsp score PAT-01_n0_custom
```

</details>

## Tests

The offline tests cover task cards, the harness and the released scores. Split checks run for tasks
already on disk. No model credentials are required.

```bash
python -m pip install -e ".[test]"
python -m pytest
```

## Citation

```bibtex
@article{yuan2026biowsp,
  title         = {{BioWSP}: {LLM} Agents are Strong Weight-space Programmers for Diverse Biomedical ML Tasks},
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

The code is available under the [MIT License](LICENSE). Each dataset retains its source terms.
See the [dataset card](https://huggingface.co/datasets/tomyuanyucheng/bioWSP) and each task's
`LICENSE.md` for permitted uses and required citations.
