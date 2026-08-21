"""Sequence-derived biophysical properties: molecular weight, isoelectric
point, instability index, aromaticity, and Kyte-Doolittle hydrophobicity
profile, computed per chain via Biopython's ProtParam.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from Bio.SeqUtils.ProtParam import ProteinAnalysis

from .logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ChainBiophysics:
    chain_id: str
    length: int
    molecular_weight_da: float
    isoelectric_point: float
    instability_index: float
    aromaticity: float
    gravy: float  # grand average of hydropathy
    hydrophobicity_profile: List[float]  # sliding-window Kyte-Doolittle scores


def analyze_chain(chain_id: str, sequence: str, window: int = 9) -> ChainBiophysics:
    """Compute standard biophysical descriptors for one chain's sequence.

    Non-standard residues (represented as 'X' during parsing) are stripped
    before analysis since ProtParam only accepts the 20 standard amino acids.
    """
    clean_seq = sequence.replace("X", "")
    if len(clean_seq) < window:
        logger.warning(
            "Chain %s too short (%d aa) for a %d-residue hydrophobicity window",
            chain_id, len(clean_seq), window,
        )

    analysis = ProteinAnalysis(clean_seq)
    profile = analysis.protein_scale(
        {  # Kyte & Doolittle, 1982
            "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
            "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
            "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
            "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
        },
        window=window,
    ) if len(clean_seq) >= window else []

    return ChainBiophysics(
        chain_id=chain_id,
        length=len(clean_seq),
        molecular_weight_da=analysis.molecular_weight(),
        isoelectric_point=analysis.isoelectric_point(),
        instability_index=analysis.instability_index(),
        aromaticity=analysis.aromaticity(),
        gravy=analysis.gravy(),
        hydrophobicity_profile=list(profile),
    )


def analyze_all_chains(chain_sequences: Dict[str, str]) -> Dict[str, ChainBiophysics]:
    """Run ``analyze_chain`` for every chain sequence in a structure."""
    results = {}
    for chain_id, seq in chain_sequences.items():
        try:
            results[chain_id] = analyze_chain(chain_id, seq)
        except Exception as exc:
            logger.warning("Skipping biophysics for chain %s: %s", chain_id, exc)
    return results
