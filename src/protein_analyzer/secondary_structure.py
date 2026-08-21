"""Backbone dihedral geometry: phi/psi angles, Ramachandran classification,
and optional DSSP-based secondary structure when the ``mkdssp`` binary is
available on the system.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import List, Optional

from Bio.PDB.Polypeptide import PPBuilder
from Bio.PDB.Structure import Structure

from .logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DihedralPoint:
    chain_id: str
    residue_index: int
    resname: str
    phi: Optional[float]  # degrees
    psi: Optional[float]  # degrees
    region: str


def _classify_ramachandran(phi: float, psi: float) -> str:
    """Approximate Ramachandran region classification.

    This is a coarse, boundary-box classifier (not a statistical density
    model) intended for quick visualization and summary statistics, not
    for publication-grade secondary structure assignment. For that, run
    DSSP if available (see ``dssp_secondary_structure``).
    """
    if -145 <= phi <= -35 and -70 <= psi <= 50:
        return "alpha-helix"
    if -180 <= phi <= -45 and 90 <= psi <= 180 or -180 <= phi <= -45 and -180 <= psi <= -150:
        return "beta-sheet"
    if 35 <= phi <= 90 and -20 <= psi <= 90:
        return "left-handed-helix"
    return "other/loop"


def compute_dihedrals(structure: Structure) -> List[DihedralPoint]:
    """Compute phi/psi backbone dihedral angles for every residue with a
    complete peptide bond neighbourhood, and classify each into a coarse
    Ramachandran region.
    """
    import math

    builder = PPBuilder()
    points: List[DihedralPoint] = []

    model = next(iter(structure))
    for chain in model:
        polypeptides = builder.build_peptides(chain)
        for pp in polypeptides:
            angles = pp.get_phi_psi_list()
            for idx, (residue, (phi, psi)) in enumerate(zip(pp, angles)):
                if phi is None or psi is None:
                    continue
                phi_deg = math.degrees(phi)
                psi_deg = math.degrees(psi)
                region = _classify_ramachandran(phi_deg, psi_deg)
                points.append(
                    DihedralPoint(
                        chain_id=chain.id,
                        residue_index=residue.id[1],
                        resname=residue.get_resname(),
                        phi=phi_deg,
                        psi=psi_deg,
                        region=region,
                    )
                )
    logger.info("Computed %d phi/psi dihedral pairs", len(points))
    return points


def dssp_available() -> bool:
    """Check whether the external ``mkdssp`` binary is installed."""
    return shutil.which("mkdssp") is not None or shutil.which("dssp") is not None


def dssp_secondary_structure(structure, pdb_file: str) -> Optional[dict]:
    """Run DSSP for accurate secondary structure + solvent accessibility,
    if the ``mkdssp``/``dssp`` binary is installed. Returns None (with a
    log warning) if it isn't -- callers should fall back to the
    Ramachandran-based approximation from ``compute_dihedrals``.
    """
    if not dssp_available():
        logger.warning(
            "DSSP binary not found on PATH; skipping exact secondary "
            "structure / solvent accessibility. Install 'dssp' or "
            "'mkdssp' for publication-grade results."
        )
        return None

    from Bio.PDB.DSSP import DSSP

    model = next(iter(structure))
    try:
        dssp = DSSP(model, pdb_file)
    except Exception as exc:
        logger.warning("DSSP run failed: %s", exc)
        return None

    results = {}
    for key in dssp.keys():
        chain_id, res_id = key
        aa, ss, rel_asa = dssp[key][1], dssp[key][2], dssp[key][3]
        results[(chain_id, res_id[1])] = {
            "aa": aa,
            "secondary_structure": ss,
            "relative_solvent_accessibility": rel_asa,
        }
    logger.info("DSSP assigned secondary structure for %d residues", len(results))
    return results
