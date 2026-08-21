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
│   └── logging_config.py
├── tests/                       # pytest unit tests, offline (no network needed)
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
