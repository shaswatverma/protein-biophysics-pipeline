"""Fetch structures from the RCSB Protein Data Bank, with local caching."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from Bio.PDB import PDBList

from .logging_config import get_logger

logger = get_logger(__name__)


class PDBDownloadError(Exception):
    """Raised when a PDB structure cannot be retrieved or found locally."""


def fetch_structure(pdb_id: str, cache_dir: str = "pdb_files", local_path: Optional[str] = None) -> str:
    """Return a filepath to a PDB structure file, downloading it if needed.

    Parameters
    ----------
    pdb_id : str
        Four-character PDB identifier, e.g. "1HHO".
    cache_dir : str
        Directory used to cache downloaded structures.
    local_path : str, optional
        If provided, this local file is used directly and no network
        call is made (useful for testing or offline analysis).

    Returns
    -------
    str
        Path to the structure file on disk.

    Raises
    ------
    PDBDownloadError
        If the file cannot be found locally or downloaded.
    """
    if local_path:
        if not os.path.exists(local_path):
            raise PDBDownloadError(f"Local file not found: {local_path}")
        logger.info("Using local structure file: %s", local_path)
        return local_path

    pdb_id = pdb_id.strip().upper()
    if len(pdb_id) != 4:
        raise PDBDownloadError(f"'{pdb_id}' is not a valid 4-character PDB ID.")

    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    pdbl = PDBList(verbose=False)
    try:
        pdb_file = pdbl.retrieve_pdb_file(pdb_id, pdir=cache_dir, file_format="pdb")
    except Exception as exc:  # network / parsing failures from Biopython
        raise PDBDownloadError(f"Failed to download '{pdb_id}': {exc}") from exc

    if not os.path.exists(pdb_file):
        raise PDBDownloadError(
            f"'{pdb_id}' was not found in the PDB. Check the ID and try again."
        )

    logger.info("Downloaded %s -> %s", pdb_id, pdb_file)
    return pdb_file
