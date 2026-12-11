"""Tests for the ESM-2 solubility benchmark (skipped if the [benchmark] extra is absent)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("sklearn")
pytest.importorskip("xgboost")
pd = pytest.importorskip("pandas")

from protein_analyzer.esm_embeddings import EmbeddingCache, embed_sequences, sequence_hash  # noqa: E402
from protein_analyzer.solubility_benchmark import run_benchmark, write_outputs  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "esol_20.csv"


@pytest.fixture(scope="module")
def esol20():
    return pd.read_csv(FIXTURE)


@pytest.fixture(scope="module")
def emb20(esol20, tmp_path_factory):
    cache = tmp_path_factory.mktemp("esm_cache")
    emb = embed_sequences(esol20["name"].tolist(), esol20["aa_seq"].tolist(), cache_dir=cache)
    return emb, cache


def test_embedding_shape_and_padding_invariance(esol20, emb20, tmp_path):
    emb, _ = emb20
    assert emb.shape == (20, 480)
    assert np.isfinite(emb).all()

    # Masked mean-pooling: a short protein's vector must not change when it is
    # batched (and therefore padded) next to a much longer one.
    short = "MKTAYIAKQR"
    long_ = "MKVLAAGIVGLLLAAPAQA" * 10
    alone = embed_sequences(["s"], [short], cache_dir=tmp_path / "a", batch_size=1)
    padded = embed_sequences(["s", "l"], [short, long_], cache_dir=tmp_path / "b", batch_size=2)
    np.testing.assert_allclose(alone[0], padded[0], atol=1e-4)


def test_embedding_cache_round_trip(esol20, emb20, monkeypatch):
    emb, cache_dir = emb20
    cache = EmbeddingCache(cache_dir)
    assert len(cache.index) == 20
    first = esol20["aa_seq"].iloc[0]
    assert cache.index[sequence_hash(first)]["id"] == esol20["name"].iloc[0]

    # A second call must be served entirely from disk: forbid loading the model.
    import protein_analyzer.esm_embeddings as mod
    monkeypatch.setattr(mod, "_load_model", lambda *a, **k: pytest.fail("model reloaded"))
    again = embed_sequences(esol20["name"].tolist(), esol20["aa_seq"].tolist(), cache_dir=cache_dir)
    np.testing.assert_array_equal(emb, again)


def test_benchmark_end_to_end(esol20, emb20, tmp_path):
    emb, _ = emb20
    result = run_benchmark(esol20, emb, threshold=0.5, n_folds=3, seed=0, split="random")
    t = result.table
    assert set(t.features) == {"baseline", "esm2", "combined"}
    assert set(t.metric) == {"roc_auc", "pr_auc", "spearman_rho", "r2"}
    assert len(t) == 2 * 3 * 2 + 2 * 3 * 2
    auc = t[t.metric == "roc_auc"]["mean"]
    assert auc.between(0, 1).all()

    paths = write_outputs(result, tmp_path / "results")
    paired = pd.read_csv(paths["paired"])
    assert len(paired) == 2 * 2 * 2  # (ROC-AUC, Spearman) x 2 learners x (esm2, combined)
    assert (paired["n_folds"] == 3).all()
    assert "Paired per-fold" in paths["markdown"].read_text(encoding="utf-8")
    for key in ("csv", "markdown", "paired", "roc", "pca"):
        assert paths[key].exists() and paths[key].stat().st_size > 0
    assert "RANDOM" in paths["markdown"].read_text(encoding="utf-8")
