import os

import pytest

from protein_analyzer.downloader import fetch_structure, PDBDownloadError
from protein_analyzer.structure_io import parse_structure, summarize_structure

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "sample.pdb")


def test_fetch_structure_local_file():
    path = fetch_structure("TEST", local_path=FIXTURE)
    assert path == FIXTURE


def test_fetch_structure_missing_local_file_raises():
    with pytest.raises(PDBDownloadError):
        fetch_structure("TEST", local_path="does_not_exist.pdb")


def test_fetch_structure_invalid_id_raises():
    with pytest.raises(PDBDownloadError):
        fetch_structure("BADID")  # not 4 chars


def test_summarize_structure_counts():
    structure = parse_structure("TEST", FIXTURE)
    summary = summarize_structure(structure, "TEST")

    assert summary.n_chains == 1
    assert summary.n_residues == 6  # 5 amino acids + 1 water
    assert summary.n_water == 1
    assert summary.chain_sequences["A"] == "AGLVS"
    assert sum(summary.aa_composition.values()) == 5
