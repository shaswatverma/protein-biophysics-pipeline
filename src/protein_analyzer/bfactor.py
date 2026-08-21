"""B-factor analysis: per-residue flexibility using CA atom temperature
factors, with simple quartile-based flagging of rigid vs flexible regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from Bio.PDB.Structure import Structure

from .logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ResidueBFactor:
    chain_id: str
    residue_index: int
    resname: str
    b_factor: float
    flag: str  # "rigid" | "typical" | "flexible"


def compute_bfactor_profile(structure: Structure) -> List[ResidueBFactor]:
    """Extract per-residue B-factors (from the CA atom) and flag outliers
    using the 25th/75th percentile of the whole structure as thresholds.
    """
    model = next(iter(structure))
    raw = []
    for chain in model:
        for residue in chain:
            if "CA" in residue:
                raw.append((chain.id, residue.id[1], residue.get_resname(), residue["CA"].get_bfactor()))

    if not raw:
        logger.warning("No CA atoms found; cannot compute B-factor profile.")
        return []

    values = np.array([r[3] for r in raw])
    q25, q75 = np.percentile(values, [25, 75])

    profile = []
    for chain_id, res_idx, resname, b in raw:
        if b <= q25:
            flag = "rigid"
        elif b >= q75:
            flag = "flexible"
        else:
            flag = "typical"
        profile.append(ResidueBFactor(chain_id, res_idx, resname, float(b), flag))

    logger.info(
        "B-factor profile: %d residues (Q25=%.2f, Q75=%.2f)", len(profile), q25, q75
    )
    return profile
