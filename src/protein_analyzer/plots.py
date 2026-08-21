"""Generate matplotlib figures for each analysis type. Each function
returns a Figure object so callers (report.py) can embed them in a PDF
or export them as standalone images.
"""

from __future__ import annotations

from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless rendering, no display needed
import matplotlib.pyplot as plt

from .biophysics import ChainBiophysics
from .bfactor import ResidueBFactor
from .secondary_structure import DihedralPoint
from .structure_io import AA3_TO_1


def plot_ramachandran(points: List[DihedralPoint], pdb_id: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = {
        "alpha-helix": "tab:blue",
        "beta-sheet": "tab:orange",
        "left-handed-helix": "tab:green",
        "other/loop": "lightgray",
    }
    for region, color in colors.items():
        xs = [p.phi for p in points if p.region == region]
        ys = [p.psi for p in points if p.region == region]
        ax.scatter(xs, ys, s=8, c=color, label=region, alpha=0.7)

    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Phi (degrees)")
    ax.set_ylabel("Psi (degrees)")
    ax.set_title(f"Ramachandran Plot — {pdb_id}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_hydrophobicity(chain_data: Dict[str, ChainBiophysics], pdb_id: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    for chain_id, data in chain_data.items():
        if data.hydrophobicity_profile:
            ax.plot(data.hydrophobicity_profile, label=f"Chain {chain_id}", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Residue position (sliding window center)")
    ax.set_ylabel("Kyte-Doolittle hydrophobicity")
    ax.set_title(f"Hydrophobicity Profile — {pdb_id}")
    if any(d.hydrophobicity_profile for d in chain_data.values()):
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "Sequence too short for sliding-window analysis",
                 ha="center", va="center", transform=ax.transAxes, color="gray")
    fig.tight_layout()
    return fig


def plot_bfactor(profile: List[ResidueBFactor], pdb_id: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    chains = sorted(set(p.chain_id for p in profile))
    for chain_id in chains:
        chain_points = [p for p in profile if p.chain_id == chain_id]
        xs = [p.residue_index for p in chain_points]
        ys = [p.b_factor for p in chain_points]
        ax.plot(xs, ys, label=f"Chain {chain_id}", linewidth=1.0)
    ax.set_xlabel("Residue number")
    ax.set_ylabel("B-factor (Å²)")
    ax.set_title(f"B-factor / Flexibility Profile — {pdb_id}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_aa_composition(aa_composition, pdb_id: str):
    items = sorted(aa_composition.items(), key=lambda x: -x[1])
    labels = [AA3_TO_1.get(k, k) for k, _ in items]
    counts = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, counts, color="tab:purple")
    ax.set_xlabel("Amino acid")
    ax.set_ylabel("Count")
    ax.set_title(f"Amino Acid Composition — {pdb_id}")
    fig.tight_layout()
    return fig
