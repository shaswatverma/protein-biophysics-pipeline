import os

from protein_analyzer.structure_io import parse_structure
from protein_analyzer.bfactor import compute_bfactor_profile
from protein_analyzer.comparison import compare_structures

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "sample.pdb")


def test_bfactor_profile_flags():
    structure = parse_structure("TEST", FIXTURE)
    profile = compute_bfactor_profile(structure)

    assert len(profile) == 5  # 5 residues with CA atoms
    flags = {p.flag for p in profile}
    assert flags.issubset({"rigid", "typical", "flexible"})


def test_compare_identical_structure_has_zero_rmsd():
    structure = parse_structure("TEST", FIXTURE)
    result = compare_structures(structure, structure, "TEST", "TEST")

    assert result.n_atoms_compared == 5
    assert result.rmsd_angstrom < 1e-6  # identical structure vs itself
