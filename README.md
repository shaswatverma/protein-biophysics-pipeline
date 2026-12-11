# Protein Structure Analyzer

[![Tests](https://github.com/shaswatverma/protein-biophysics-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/shaswatverma/protein-biophysics-pipeline/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A structural bioinformatics toolkit that downloads a protein structure from
the **Protein Data Bank (PDB)** and runs a full geometric, biophysical, and
comparative analysis on it — producing a polished PDF/HTML report at the end.

Built with [Biopython](https://biopython.org/), NumPy, and Matplotlib.

## Features

| Analysis | What it computes |
|---|---|
| **Structure overview** | Models, chains, residue/atom counts, waters, hetero groups |
| **Amino acid composition** | Per-chain residue frequency table + bar chart |
| **Backbone geometry** | Phi/psi dihedral angles and a Ramachandran plot, classified into alpha-helix / beta-sheet / left-handed-helix / loop regions |
| **Secondary structure (optional, exact)** | Full DSSP integration (helix/sheet/coil + relative solvent accessibility) when `mkdssp` is installed on the system — falls back gracefully to the Ramachandran-based approximation otherwise |
| **Biophysical properties** | Molecular weight, isoelectric point (pI), instability index, aromaticity, GRAVY, and a Kyte-Doolittle sliding-window hydrophobicity profile, per chain |
| **B-factor / flexibility profile** | Per-residue CA temperature factors, flagged as rigid / typical / flexible by quartile |
| **Structural comparison** | CA-backbone superposition + RMSD between two structures (e.g. wild-type vs. mutant, apo vs. holo) |
| **Reporting** | Auto-generated multi-page **PDF** and self-contained **HTML** report with all plots embedded |

## Architecture

```
protein-biophysics-pipeline/
├── src/protein_analyzer/
│   ├── downloader.py            # RCSB fetch + local caching + error handling
│   ├── structure_io.py          # parsing, composition, structure summary
│   ├── secondary_structure.py   # phi/psi geometry + optional DSSP integration
│   ├── biophysics.py            # ProtParam-based sequence properties
│   ├── bfactor.py               # thermal flexibility profiling
│   ├── comparison.py            # CA superposition + RMSD
│   ├── plots.py                 # all matplotlib figure generation
│   ├── report.py                # PDF + HTML report assembly
│   ├── cli.py                   # argparse command-line interface
│   ├── esm_embeddings.py        # ESM-2 mean-pooled embeddings + disk cache
│   ├── solubility_benchmark.py  # descriptors vs ESM-2 solubility benchmark
│   └── logging_config.py
├── tests/                       # pytest unit tests
├── results/                     # solubility benchmark tables + figures
└── .github/workflows/tests.yml  # CI: runs pytest on Python 3.10 & 3.11
```

Each analysis module is independent and testable on its own — the CLI just
wires them together. This mirrors how a real analysis pipeline is
structured, rather than one linear script.

## Installation

```bash
git clone https://github.com/shaswatverma/protein-biophysics-pipeline.git
cd protein-biophysics-pipeline
pip install -e .
```

This installs a short `protein-analyzer` command via the `pyproject.toml`
entry point (the repo/project is named `protein-biophysics-pipeline`, but the
CLI command itself stays short for convenience — the same way the `scikit-learn`
repo installs as `import sklearn`). For development (to run the test suite):

```bash
pip install -e ".[dev]"
pytest -v
```

## Usage

**Analyze a structure by PDB ID** (downloads automatically, caches locally):
```bash
protein-analyzer 1HHO
```

**Choose a report format:**
```bash
protein-analyzer 1HHO --format html --outdir results
```

**Analyze a structure you already have locally** (no network needed):
```bash
protein-analyzer --local-file my_structure.pdb --outdir results
```

**Compare two structures via CA-RMSD** (e.g. mutant vs. wild-type):
```bash
protein-analyzer --compare 1HHO 4HHB
```

**Verbose/debug logging:**
```bash
protein-analyzer 1HHO -v
```

Reports are written to `./reports/<PDB_ID>_report.{pdf,html}` by default.

## Protein language model benchmark: predicting solubility

Does a protein language model beat simple biophysics at predicting whether an
*E. coli* protein is soluble? This benchmark answers that on the **eSOL**
dataset ([AI4Protein/eSOL](https://huggingface.co/datasets/AI4Protein/eSOL),
`train.csv`: 2,481 proteins; columns `name`, `aa_seq`, `gene`, `label`) with a
like-for-like comparison:

| Feature set | What it is |
|---|---|
| **Biophysical descriptors (6)** | molecular weight, pI, GRAVY, aromaticity, instability index, length — computed by this package's own `biophysics.analyze_chain` (it already works on a bare sequence) |
| **ESM-2 embedding (480)** | `facebook/esm2_t12_35M_UR50D`, last hidden layer mean-pooled over real residues only (padding, BOS and EOS masked out), CPU inference |
| **Descriptors + ESM-2 (486)** | both concatenated |

Every feature set uses the **same folds, the same learners with the same fixed
hyperparameters** (no tuning), and the **same metrics**. eSOL solubility is
continuous (0–1), so both tasks are reported: **regression** on the raw value
(Spearman ρ, R²; Ridge and XGBoost) and **classification** with *soluble* defined
as label ≥ 0.5 (ROC-AUC, PR-AUC; logistic regression and XGBoost). Seed 42 throughout.

**Split strategy.** Random splits leak homology between train and test, so
sequences are clustered with **MMseqs2 at 30% identity** (80% coverage,
sensitivity 7.5) and 5-fold `StratifiedGroupKFold` keeps every cluster on one
side of each split. Cluster assignments are saved in `results/split_clusters.tsv`.
(CD-HIT is not used because it cannot cluster below 40% identity.) If MMseqs2 is not
installed, the command falls back to a random split and labels every output
"RANDOM" with this limitation spelled out.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only wheel
pip install -e ".[benchmark]"
protein-analyzer benchmark --outdir results            # --mmseqs /path/to/mmseqs if not on PATH
```

The first run downloads eSOL and embeds all 2,481 sequences (~8 min on an 8-core
laptop CPU). Embeddings are cached in `.cache/esm/` (`embeddings.npy` plus an
`index.json` keyed by the SHA-256 of each sequence, so edited sequences are
re-embedded), and later runs take about 4 minutes, mostly clustering and XGBoost.

### Results (5-fold cluster-grouped CV, mean ± SD across folds)

#### Classification (soluble = eSOL label ≥ 0.5; 1135/2481 positive)

| Features | LogReg ROC-AUC | XGBoost ROC-AUC | LogReg PR-AUC | XGBoost PR-AUC |
|---|---|---|---|---|
| Biophysical descriptors (6) | 0.789 ± 0.029 | 0.812 ± 0.019 | 0.772 ± 0.039 | 0.781 ± 0.028 |
| ESM-2 embedding (480) | 0.797 ± 0.011 | 0.814 ± 0.018 | 0.772 ± 0.023 | 0.790 ± 0.026 |
| Descriptors + ESM-2 (486) | 0.802 ± 0.008 | 0.835 ± 0.016 | 0.775 ± 0.021 | 0.808 ± 0.025 |

#### Regression (continuous eSOL solubility, 0-1)

| Features | Ridge Spearman ρ | XGBoost Spearman ρ | Ridge R² | XGBoost R² |
|---|---|---|---|---|
| Biophysical descriptors (6) | 0.550 ± 0.045 | 0.602 ± 0.029 | 0.271 ± 0.046 | 0.366 ± 0.034 |
| ESM-2 embedding (480) | 0.563 ± 0.015 | 0.604 ± 0.030 | 0.258 ± 0.034 | 0.362 ± 0.033 |
| Descriptors + ESM-2 (486) | 0.575 ± 0.019 | 0.652 ± 0.035 | 0.276 ± 0.038 | 0.428 ± 0.046 |

Values are mean ± SD across 5 folds (seed 42). Split: 5-fold CV grouped by MMseqs2 clusters at 30% sequence identity (2176 clusters); no cluster spans train and test.

#### Paired per-fold comparison against the descriptor baseline

| Metric | Model | Features | Per-fold difference | Mean ± SD | Folds won | Paired t p |
|---|---|---|---|---|---|---|
| roc_auc | LogReg | ESM-2 embedding (480) | +0.024, +0.040, +0.005, -0.017, -0.013 | +0.008 ± 0.024 | 3/5 | 0.511 |
| roc_auc | LogReg | Descriptors + ESM-2 (486) | +0.034, +0.041, +0.013, -0.012, -0.010 | +0.013 ± 0.025 | 3/5 | 0.295 |
| roc_auc | XGBoost | ESM-2 embedding (480) | -0.008, +0.012, +0.017, -0.014, +0.003 | +0.002 ± 0.013 | 3/5 | 0.753 |
| roc_auc | XGBoost | Descriptors + ESM-2 (486) | +0.025, +0.025, +0.031, +0.013, +0.021 | +0.023 ± 0.007 | 5/5 | 0.002 |
| spearman_rho | Ridge | ESM-2 embedding (480) | +0.040, +0.055, +0.025, -0.024, -0.030 | +0.013 ± 0.038 | 3/5 | 0.478 |
| spearman_rho | Ridge | Descriptors + ESM-2 (486) | +0.057, +0.056, +0.045, -0.016, -0.018 | +0.025 ± 0.038 | 3/5 | 0.220 |
| spearman_rho | XGBoost | ESM-2 embedding (480) | -0.017, +0.016, +0.042, -0.026, -0.007 | +0.002 ± 0.028 | 2/5 | 0.902 |
| spearman_rho | XGBoost | Descriptors + ESM-2 (486) | +0.055, +0.030, +0.073, +0.031, +0.060 | +0.050 ± 0.019 | 5/5 | 0.004 |

Every condition is scored on the same folds, so differences are paired by fold. With this few folds the p-values are indicative only; the folds-won count is the more direct consistency check.

Full table: `results/paired_comparison.csv`.

![ROC curves](results/roc_curves.png)

![ESM-2 embedding PCA](results/esm2_pca.png)

### What the numbers mean

On their own, ESM-2 embeddings did **not** clearly beat six hand-computed
descriptors: ROC-AUC 0.814 vs 0.812 with XGBoost and 0.797 vs 0.789 with logistic
regression, gaps smaller than one fold-to-fold standard deviation. Regression is
the same story (Spearman 0.604 vs 0.602). The clearest gain came from
**combining** them: XGBoost on descriptors + ESM-2 reached ROC-AUC 0.835 ± 0.016
and Spearman 0.652 ± 0.035. Because every condition uses the same folds, the
paired check is the fairer test, and it shows this gain is consistent for
**XGBoost only**: combined beat the baseline in 5/5 folds (ROC-AUC +0.023 ± 0.007,
paired t p = 0.002; Spearman +0.050 ± 0.019, p = 0.004). With the linear models
the combined set won only 3/5 folds (p > 0.2), and ESM-2 alone never beat the
baseline reliably with any model (2-3/5 folds won). So the embedding seems to add
some information the global descriptors miss, which a non-linear model can use
alongside them, but the effect is small (about +0.02 AUC), and with 5 folds on
one dataset the p-values are indicative rather than conclusive. The PCA shows no
obvious solubility gradient in the first two components, consistent with the
signal being weak and spread across many dimensions. Caveats: this is the
smallest ESM-2 model with simple mean pooling and untuned models, all scores are
from cross-validation on the eSOL training file rather than an independent test
set, and at 30% identity eSOL forms 2,176 clusters for 2,481 proteins, so the
grouped split removes only a modest amount of homology. Published eSOL models
that fine-tune larger language models report higher scores; this benchmark
shows what a frozen small model adds on a CPU, not the ceiling.

The tests for this feature (`tests/test_solubility_benchmark.py`) download the
35M-parameter ESM-2 weights once (cached in CI) and are skipped automatically
when the `[benchmark]` extra is not installed.

## Optional: exact secondary structure via DSSP

The Ramachandran-based classification in this package is a fast, dependency-free
approximation. For publication-grade secondary structure assignment and
solvent accessibility, install DSSP:

```bash
# Debian/Ubuntu
sudo apt-get install dssp
# or via conda
conda install -c salilab dssp
```

The pipeline detects `mkdssp`/`dssp` on your `PATH` automatically and uses it
when available — no code changes needed.

## Testing

All tests run offline against a small synthetic PDB fixture in
`tests/fixtures/sample.pdb`, so CI doesn't depend on RCSB availability:

```bash
pytest -v
```

## Example output

Running `protein-analyzer 1HHO` produces a report containing:
- A structure overview table
- An amino acid composition bar chart
- A Ramachandran plot colored by backbone region
- A hydrophobicity profile across the sequence
- A per-residue B-factor/flexibility plot

## License

MIT
