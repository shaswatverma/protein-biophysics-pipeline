"""Compare two protein structures via CA-atom superposition and RMSD --
useful for e.g. wild-type vs mutant, or apo vs holo comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from Bio.PDB.Structure import Structure
from Bio.PDB.Superimposer import Superimposer

from .logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ComparisonResult:
    pdb_id_a: str
    pdb_id_b: str
    n_atoms_compared: int
    rmsd_angstrom: float
    chain_a: str
    chain_b: str


def _first_chain_ca_atoms(structure: Structure, chain_id: str = None):
    model = next(iter(structure))
    chain = model[chain_id] if chain_id else next(iter(model))
    atoms = [res["CA"] for res in chain if "CA" in res]
    return chain.id, atoms


def compare_structures(
    struct_a: Structure,
    struct_b: Structure,
    pdb_id_a: str,
    pdb_id_b: str,
    chain_a: str = None,
    chain_b: str = None,
) -> ComparisonResult:
    """Superimpose the CA backbone of one chain from each structure and
    return the RMSD. If the two chains differ in length, the comparison
    is truncated to the shorter of the two (a simple positional
    alignment -- for divergent sequences, align first and map residues
    before comparing).
    """
    id_a, atoms_a = _first_chain_ca_atoms(struct_a, chain_a)
    id_b, atoms_b = _first_chain_ca_atoms(struct_b, chain_b)

    n = min(len(atoms_a), len(atoms_b))
    if n == 0:
        raise ValueError("No CA atoms available for comparison in one or both structures.")

    atoms_a, atoms_b = atoms_a[:n], atoms_b[:n]

    sup = Superimposer()
    sup.set_atoms(atoms_a, atoms_b)
    rmsd = sup.rms

    logger.info(
        "RMSD(%s chain %s, %s chain %s) over %d CA atoms = %.3f Å",
        pdb_id_a, id_a, pdb_id_b, id_b, n, rmsd,
    )

    return ComparisonResult(
        pdb_id_a=pdb_id_a,
        pdb_id_b=pdb_id_b,
        n_atoms_compared=n,
        rmsd_angstrom=rmsd,
        chain_a=id_a,
        chain_b=id_b,
    )
