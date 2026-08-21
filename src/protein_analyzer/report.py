"""Assemble all analysis results into a PDF report (via matplotlib
PdfPages) and/or a standalone HTML report with embedded plots -- so
results are shareable without needing to re-run anything.
"""

from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .biophysics import ChainBiophysics
from .bfactor import ResidueBFactor
from .comparison import ComparisonResult
from .secondary_structure import DihedralPoint
from .structure_io import StructureSummary
from .logging_config import get_logger
from . import plots as plotmod

logger = get_logger(__name__)


def _summary_text_figure(summary: StructureSummary, chain_bio: Dict[str, ChainBiophysics]):
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.axis("off")

    lines = [
        f"Protein Structure Analysis Report",
        f"PDB ID: {summary.pdb_id}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "STRUCTURE OVERVIEW",
        "-" * 50,
        f"Models:          {summary.n_models}",
        f"Chains:          {summary.n_chains}",
        f"Total residues:  {summary.n_residues}",
        f"Total atoms:     {summary.n_atoms}",
        f"Water molecules: {summary.n_water}",
        f"Hetero groups:   {dict(summary.hetero_groups) or 'none'}",
        "",
        "BIOPHYSICAL PROPERTIES (per chain)",
        "-" * 50,
    ]
    for chain_id, bio in chain_bio.items():
        lines += [
            f"Chain {chain_id}: length={bio.length} aa, "
            f"MW={bio.molecular_weight_da/1000:.2f} kDa, "
            f"pI={bio.isoelectric_point:.2f}",
            f"    instability_index={bio.instability_index:.2f} "
            f"({'unstable' if bio.instability_index > 40 else 'stable'} prediction), "
            f"GRAVY={bio.gravy:.3f}, aromaticity={bio.aromaticity:.3f}",
        ]

    ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9,
            transform=ax.transAxes)
    return fig


def generate_pdf_report(
    output_path: str,
    summary: StructureSummary,
    chain_bio: Dict[str, ChainBiophysics],
    dihedrals: List[DihedralPoint],
    bfactors: List[ResidueBFactor],
    comparison: Optional[ComparisonResult] = None,
) -> str:
    """Write a multi-page PDF report and return the output path."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    figures = [_summary_text_figure(summary, chain_bio)]
    if summary.aa_composition:
        figures.append(plotmod.plot_aa_composition(summary.aa_composition, summary.pdb_id))
    if dihedrals:
        figures.append(plotmod.plot_ramachandran(dihedrals, summary.pdb_id))
    if chain_bio:
        figures.append(plotmod.plot_hydrophobicity(chain_bio, summary.pdb_id))
    if bfactors:
        figures.append(plotmod.plot_bfactor(bfactors, summary.pdb_id))

    with PdfPages(output_path) as pdf:
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)

    logger.info("PDF report written to %s", output_path)
    return output_path


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def generate_html_report(
    output_path: str,
    summary: StructureSummary,
    chain_bio: Dict[str, ChainBiophysics],
    dihedrals: List[DihedralPoint],
    bfactors: List[ResidueBFactor],
    comparison: Optional[ComparisonResult] = None,
) -> str:
    """Write a standalone, self-contained HTML report (plots embedded as
    base64 PNGs) and return the output path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    images_html = ""
    if summary.aa_composition:
        img = _fig_to_base64(plotmod.plot_aa_composition(summary.aa_composition, summary.pdb_id))
        images_html += f'<h2>Amino Acid Composition</h2><img src="data:image/png;base64,{img}">'
    if dihedrals:
        img = _fig_to_base64(plotmod.plot_ramachandran(dihedrals, summary.pdb_id))
        images_html += f'<h2>Ramachandran Plot</h2><img src="data:image/png;base64,{img}">'
    if chain_bio:
        img = _fig_to_base64(plotmod.plot_hydrophobicity(chain_bio, summary.pdb_id))
        images_html += f'<h2>Hydrophobicity Profile</h2><img src="data:image/png;base64,{img}">'
    if bfactors:
        img = _fig_to_base64(plotmod.plot_bfactor(bfactors, summary.pdb_id))
        images_html += f'<h2>B-factor / Flexibility Profile</h2><img src="data:image/png;base64,{img}">'

    bio_rows = "".join(
        f"<tr><td>{cid}</td><td>{b.length}</td><td>{b.molecular_weight_da/1000:.2f}</td>"
        f"<td>{b.isoelectric_point:.2f}</td><td>{b.instability_index:.2f}</td>"
        f"<td>{b.gravy:.3f}</td></tr>"
        for cid, b in chain_bio.items()
    )

    comparison_html = ""
    if comparison:
        comparison_html = f"""
        <h2>Structural Comparison</h2>
        <p>{comparison.pdb_id_a} (chain {comparison.chain_a}) vs
           {comparison.pdb_id_b} (chain {comparison.chain_b}):
           <b>RMSD = {comparison.rmsd_angstrom:.3f} Å</b>
           over {comparison.n_atoms_compared} CA atoms.</p>
        """

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Protein Analysis Report — {summary.pdb_id}</title>
<style>
  body {{ font-family: -apple-system, Arial, sans-serif; max-width: 900px; margin: 40px auto; color: #222; }}
  h1 {{ border-bottom: 3px solid #4a4a8a; padding-bottom: 8px; }}
  h2 {{ color: #4a4a8a; margin-top: 40px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
  th {{ background: #4a4a8a; color: white; }}
  img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; margin: 10px 0; }}
  .meta {{ color: #666; font-size: 0.9em; }}
</style></head>
<body>
  <h1>Protein Structure Analysis Report</h1>
  <p class="meta">PDB ID: <b>{summary.pdb_id}</b> &middot; generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

  <h2>Structure Overview</h2>
  <table>
    <tr><th>Models</th><th>Chains</th><th>Residues</th><th>Atoms</th><th>Water</th><th>Hetero groups</th></tr>
    <tr><td>{summary.n_models}</td><td>{summary.n_chains}</td><td>{summary.n_residues}</td>
        <td>{summary.n_atoms}</td><td>{summary.n_water}</td><td>{dict(summary.hetero_groups) or '—'}</td></tr>
  </table>

  <h2>Biophysical Properties</h2>
  <table>
    <tr><th>Chain</th><th>Length (aa)</th><th>MW (kDa)</th><th>pI</th><th>Instability index</th><th>GRAVY</th></tr>
    {bio_rows}
  </table>

  {comparison_html}
  {images_html}
</body></html>"""

    Path(output_path).write_text(html, encoding="utf-8")
    logger.info("HTML report written to %s", output_path)
    return output_path
