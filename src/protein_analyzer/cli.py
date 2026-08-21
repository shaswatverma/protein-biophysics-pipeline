"""Command-line interface for the protein analysis pipeline.

Examples
--------
    protein-analyzer 1HHO
    protein-analyzer 1HHO --format html --outdir results
    protein-analyzer --local-file my_structure.pdb --pdb-id CUSTOM
    protein-analyzer --compare 1HHO 4HHB
"""

from __future__ import annotations

import argparse
import sys

from .downloader import fetch_structure, PDBDownloadError
from .structure_io import parse_structure, summarize_structure
from .secondary_structure import compute_dihedrals, dssp_available, dssp_secondary_structure
from .biophysics import analyze_all_chains
from .bfactor import compute_bfactor_profile
from .comparison import compare_structures
from .report import generate_pdf_report, generate_html_report
from .logging_config import get_logger

logger = get_logger(__name__)


def _run_single_analysis(pdb_id: str, local_file: str, outdir: str, fmt: str, verbose: bool):
    pdb_file = fetch_structure(pdb_id, local_path=local_file)
    structure = parse_structure(pdb_id, pdb_file)
    summary = summarize_structure(structure, pdb_id)
    dihedrals = compute_dihedrals(structure)
    chain_bio = analyze_all_chains(summary.chain_sequences)
    bfactors = compute_bfactor_profile(structure)

    if dssp_available():
        dssp_secondary_structure(structure, pdb_file)  # logged; extend as needed

    print(f"\n{'='*70}\nANALYSIS SUMMARY — {pdb_id}\n{'='*70}")
    print(f"Chains: {summary.n_chains} | Residues: {summary.n_residues} | Atoms: {summary.n_atoms}")
    for chain_id, bio in chain_bio.items():
        print(
            f"  Chain {chain_id}: {bio.length} aa, "
            f"MW={bio.molecular_weight_da/1000:.2f} kDa, pI={bio.isoelectric_point:.2f}"
        )

    paths = []
    if fmt in ("pdf", "both"):
        paths.append(generate_pdf_report(
            f"{outdir}/{pdb_id}_report.pdf", summary, chain_bio, dihedrals, bfactors
        ))
    if fmt in ("html", "both"):
        paths.append(generate_html_report(
            f"{outdir}/{pdb_id}_report.html", summary, chain_bio, dihedrals, bfactors
        ))

    for p in paths:
        print(f"Report written: {p}")


def _run_comparison(pdb_id_a: str, pdb_id_b: str, outdir: str):
    file_a = fetch_structure(pdb_id_a)
    file_b = fetch_structure(pdb_id_b)
    struct_a = parse_structure(pdb_id_a, file_a)
    struct_b = parse_structure(pdb_id_b, file_b)
    result = compare_structures(struct_a, struct_b, pdb_id_a, pdb_id_b)

    print(f"\n{'='*70}\nSTRUCTURAL COMPARISON: {pdb_id_a} vs {pdb_id_b}\n{'='*70}")
    print(f"Chain {result.chain_a} vs chain {result.chain_b}, {result.n_atoms_compared} CA atoms")
    print(f"RMSD = {result.rmsd_angstrom:.3f} Å")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="protein-analyzer",
        description="Structural bioinformatics analysis pipeline for PDB structures.",
    )
    parser.add_argument("pdb_id", nargs="?", help="4-character PDB ID, e.g. 1HHO")
    parser.add_argument("--local-file", help="Analyze a local PDB file instead of downloading")
    parser.add_argument("--compare", nargs=2, metavar=("PDB_ID_A", "PDB_ID_B"),
                         help="Compare two structures via CA-RMSD instead of single analysis")
    parser.add_argument("--outdir", default="reports", help="Directory to write reports into")
    parser.add_argument("--format", choices=["pdf", "html", "both"], default="both",
                         help="Report format to generate")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.compare:
            _run_comparison(args.compare[0], args.compare[1], args.outdir)
        elif args.pdb_id or args.local_file:
            pdb_id = args.pdb_id or "CUSTOM"
            _run_single_analysis(pdb_id, args.local_file, args.outdir, args.format, args.verbose)
        else:
            parser.print_help()
            return 1
    except PDBDownloadError as exc:
        logger.error(str(exc))
        return 1
    except Exception as exc:  # last-resort guard so users see a clean message
        logger.error("Unexpected error: %s", exc)
        if args.verbose:
            raise
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
