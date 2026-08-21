from protein_analyzer.biophysics import analyze_chain, analyze_all_chains


def test_analyze_chain_basic_properties():
    result = analyze_chain("A", "AGLVS", window=3)
    assert result.chain_id == "A"
    assert result.length == 5
    assert result.molecular_weight_da > 0
    assert isinstance(result.isoelectric_point, float)
    assert len(result.hydrophobicity_profile) > 0


def test_analyze_chain_strips_non_standard_residues():
    # 'X' represents non-standard residues from parsing; should be dropped
    result = analyze_chain("A", "AGXLVS", window=3)
    assert result.length == 5


def test_analyze_all_chains_multiple():
    results = analyze_all_chains({"A": "AGLVS", "B": "MKVLA"})
    assert set(results.keys()) == {"A", "B"}
    assert all(r.length == 5 for r in results.values())
