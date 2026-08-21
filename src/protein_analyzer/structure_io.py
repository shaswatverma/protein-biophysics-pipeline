"""Parsing and basic structural summaries (models, chains, residues, hetero groups)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

from Bio.PDB import PDBParser, is_aa
from Bio.PDB.Structure import Structure

from .logging_config import get_logger

logger = get_logger(__name__)

AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


@dataclass
class StructureSummary:
    pdb_id: str
    n_models: int
    n_chains: int
    n_residues: int
    n_atoms: int
    n_water: int
    hetero_groups: Counter = field(default_factory=Counter)
    aa_composition: Counter = field(default_factory=Counter)
    chain_sequences: Dict[str, str] = field(default_factory=dict)


def parse_structure(pdb_id: str, pdb_file: str) -> Structure:
    """Parse a PDB file into a Biopython Structure object."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_file)
    logger.info("Parsed structure %s from %s", pdb_id, pdb_file)
    return structure


def summarize_structure(structure: Structure, pdb_id: str) -> StructureSummary:
    """Compute counts of models/chains/residues/atoms plus composition tables."""
    n_chains = 0
    n_residues = 0
    n_atoms = 0
    n_water = 0
    hetero_groups: Counter = Counter()
    aa_composition: Counter = Counter()
    chain_sequences: Dict[str, str] = {}

    for model in structure:
        n_chains += len(model)
        for chain in model:
            n_residues += len(chain)
            seq_chars: List[str] = []
            for residue in chain:
                n_atoms += len(residue)
                hetflag = residue.id[0]
                if hetflag == "W":
                    n_water += 1
                elif hetflag != " ":
                    hetero_groups[residue.get_resname()] += 1
                if is_aa(residue, standard=True):
                    resname = residue.get_resname()
                    aa_composition[resname] += 1
                    seq_chars.append(AA3_TO_1.get(resname, "X"))
            if seq_chars:
                chain_sequences[chain.id] = "".join(seq_chars)
        break  # only summarize the first model (NMR structures can have many)

    return StructureSummary(
        pdb_id=pdb_id,
        n_models=len(structure),
        n_chains=n_chains,
        n_residues=n_residues,
        n_atoms=n_atoms,
        n_water=n_water,
        hetero_groups=hetero_groups,
        aa_composition=aa_composition,
        chain_sequences=chain_sequences,
    )
