"""Solubility benchmark: biophysical descriptors vs ESM-2 embeddings.

Predicts E. coli protein solubility (eSOL) from three feature sets under the
same cross-validation folds, the same learners and the same metrics:

* ``baseline``  - sequence descriptors from :mod:`protein_analyzer.biophysics`
* ``esm2``      - mean-pooled ESM-2 embeddings (:mod:`protein_analyzer.esm_embeddings`)
* ``combined``  - both concatenated

eSOL solubility is continuous in [0, 1], so both tasks are reported:
regression on the raw value (Spearman rho, R^2) and classification after
binarising at ``threshold`` (ROC-AUC, PR-AUC).

Folds are built from sequence clusters (MMseqs2, 30% identity) so homologous
proteins never sit on both sides of a split. If MMseqs2 is unavailable the
benchmark falls back to a random split and says so in every output.

Heavy dependencies (torch, transformers, scikit-learn, xgboost, pandas) are
imported lazily; install them with ``pip install -e ".[benchmark]"``.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .biophysics import analyze_chain
from .logging_config import get_logger

logger = get_logger(__name__)

ESOL_URL = "https://huggingface.co/datasets/AI4Protein/eSOL/resolve/main/train.csv"
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
BASELINE_COLUMNS = [
    "molecular_weight_da", "isoelectric_point", "gravy",
    "aromaticity", "instability_index", "length",
]
FEATURE_SETS = ["baseline", "esm2", "combined"]
FEATURE_LABELS = {
    "baseline": "Biophysical descriptors (6)",
    "esm2": "ESM-2 embedding (480)",
    "combined": "Descriptors + ESM-2 (486)",
}
MIN_SEQ_ID = 0.30


# --------------------------------------------------------------------------- data

def load_esol(path: str | Path = "data/esol/train.csv", download: bool = True):
    """Load eSOL train.csv (columns: name, aa_seq, gene, label), downloading if missing."""
    import pandas as pd

    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading eSOL from %s", ESOL_URL)
        urllib.request.urlretrieve(ESOL_URL, path)
    df = pd.read_csv(path)
    missing = {"name", "aa_seq", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    df = df.dropna(subset=["aa_seq", "label"]).reset_index(drop=True)
    df["aa_seq"] = df["aa_seq"].str.upper().str.strip()
    return df


def baseline_features(sequences: Sequence[str]) -> np.ndarray:
    """Descriptor matrix computed with the package's existing ``analyze_chain``.

    ``analyze_chain`` already works on a bare sequence; non-standard letters are
    mapped to 'X' here (which ``analyze_chain`` strips) rather than changing it.
    """
    rows = []
    for i, seq in enumerate(sequences):
        clean = "".join(c if c in STANDARD_AA else "X" for c in seq)
        bio = analyze_chain(str(i), clean, window=min(9, max(1, len(clean))))
        rows.append([getattr(bio, c) for c in BASELINE_COLUMNS])
    return np.asarray(rows, dtype=np.float64)


# --------------------------------------------------------------------- splitting

def find_mmseqs(explicit: Optional[str] = None) -> Optional[str]:
    for cand in (explicit, os.environ.get("MMSEQS"), shutil.which("mmseqs")):
        if cand and Path(cand).exists() or (cand and shutil.which(cand)):
            return cand
    return None


def cluster_sequences(
    ids: Sequence[str],
    sequences: Sequence[str],
    method: str = "auto",
    mmseqs_bin: Optional[str] = None,
    min_seq_id: float = MIN_SEQ_ID,
) -> Tuple[np.ndarray, str]:
    """Assign each sequence a cluster label.

    Returns ``(labels, method_used)`` where ``method_used`` is ``"mmseqs2"`` or
    ``"random"``. With ``"random"`` every protein is its own group, i.e. an
    ordinary (homology-unaware) split.
    """
    if method not in {"auto", "mmseqs2", "random"}:
        raise ValueError(method)
    binary = find_mmseqs(mmseqs_bin) if method != "random" else None
    if binary is None:
        if method == "mmseqs2":
            raise RuntimeError("MMseqs2 requested but not found (set --mmseqs or $MMSEQS)")
        if method == "auto":
            logger.warning("MMseqs2 not found: FALLING BACK TO A RANDOM SPLIT "
                           "(homologous proteins may leak between train and test)")
        return np.arange(len(ids)), "random"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fasta = tmp / "seqs.fasta"
        # integer headers and LF line endings (CRLF ends up inside MMseqs2 headers on Windows)
        with open(fasta, "w", newline="\n") as fh:
            fh.write("".join(f">{k}\n{s}\n" for k, s in enumerate(sequences)))
        cmd = [
            binary, "easy-cluster", fasta.as_posix(), (tmp / "clu").as_posix(),
            (tmp / "work").as_posix(),
            "--min-seq-id", str(min_seq_id), "-c", "0.8", "--cov-mode", "0",
            "-s", "7.5", "--threads", "1", "-v", "1",
        ]
        logger.info("Clustering %d sequences with MMseqs2 at %.0f%% identity",
                    len(ids), 100 * min_seq_id)
        env = dict(os.environ)
        # the Windows build calls helper tools (busybox) that live next to mmseqs.exe
        env["PATH"] = str(Path(binary).resolve().parent) + os.pathsep + env.get("PATH", "")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        tsv = tmp / "clu_cluster.tsv"
        if not tsv.exists():
            # Some builds (e.g. Windows) crash in the final FASTA-export step after the
            # clustering itself has finished; the membership table is still in the work dir.
            found = sorted((tmp / "work").glob("*/cluster.tsv"))
            if not found:
                raise RuntimeError(f"MMseqs2 failed (exit {proc.returncode}): "
                                   f"{(proc.stderr or proc.stdout)[-500:]}")
            tsv = found[0]
        rep_of: Dict[str, str] = {}
        for line in tsv.read_text().splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            rep, member = parts
            rep_of[member] = rep
    reps = sorted(set(rep_of.values()))
    rep_idx = {r: k for k, r in enumerate(reps)}
    missing = [k for k in range(len(ids)) if str(k) not in rep_of]
    if missing:
        raise RuntimeError(f"MMseqs2 output lacks {len(missing)} of {len(ids)} sequences")
    labels = np.array([rep_idx[rep_of[str(k)]] for k in range(len(ids))])
    return labels, "mmseqs2"


def make_folds(groups: np.ndarray, y_bin: np.ndarray, n_folds: int, seed: int):
    """Stratified, group-aware folds; no group ever spans train and test."""
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(cv.split(np.zeros(len(groups)), y_bin, groups))
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test]), "cluster leaked across split"
    return folds


# ------------------------------------------------------------------------ models

def _classifiers(seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    return {
        "LogReg": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", n_jobs=4, random_state=seed),
    }


def _regressors(seed: int):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "XGBoost": lambda: XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", n_jobs=4, random_state=seed),
    }


@dataclass
class BenchmarkResult:
    table: "object"  # pandas.DataFrame, one row per task/model/features/metric
    oof: Dict[Tuple[str, str], np.ndarray]  # (model, features) -> OOF P(soluble)
    y_bin: np.ndarray
    y: np.ndarray
    embeddings: np.ndarray
    info: Dict[str, object] = field(default_factory=dict)


def run_benchmark(
    df,
    embeddings: np.ndarray,
    threshold: float = 0.5,
    n_folds: int = 5,
    seed: int = 42,
    split: str = "auto",
    mmseqs_bin: Optional[str] = None,
) -> BenchmarkResult:
    """Cross-validate every (task, learner, feature set) on identical folds."""
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

    random.seed(seed)
    np.random.seed(seed)

    ids = df["name"].astype(str).tolist()
    seqs = df["aa_seq"].tolist()
    y = df["label"].to_numpy(dtype=float)
    y_bin = (y >= threshold).astype(int)

    X_base = baseline_features(seqs)
    features = {
        "baseline": X_base,
        "esm2": embeddings,
        "combined": np.hstack([X_base, embeddings]),
    }

    groups, split_used = cluster_sequences(ids, seqs, split, mmseqs_bin)
    folds = make_folds(groups, y_bin, n_folds, seed)

    rows: List[dict] = []
    oof: Dict[Tuple[str, str], np.ndarray] = {}

    def record(task, model, fs, metric, values):
        rows.append({
            "task": task, "model": model, "features": fs, "metric": metric,
            "mean": float(np.nanmean(values)), "std": float(np.nanstd(values, ddof=1)),
            "folds": ";".join(f"{v:.4f}" for v in values),
        })

    for model_name, factory in _classifiers(seed).items():
        for fs in FEATURE_SETS:
            X = features[fs]
            pred = np.full(len(y), np.nan)
            aucs, aps = [], []
            for train, test in folds:
                clf = factory().fit(X[train], y_bin[train])
                p = clf.predict_proba(X[test])[:, 1]
                pred[test] = p
                both = len(set(y_bin[test])) == 2
                aucs.append(roc_auc_score(y_bin[test], p) if both else np.nan)
                aps.append(average_precision_score(y_bin[test], p) if both else np.nan)
            oof[(model_name, fs)] = pred
            record("classification", model_name, fs, "roc_auc", aucs)
            record("classification", model_name, fs, "pr_auc", aps)
            logger.info("classification %-8s %-9s ROC-AUC %.3f ± %.3f",
                        model_name, fs, np.nanmean(aucs), np.nanstd(aucs, ddof=1))

    for model_name, factory in _regressors(seed).items():
        for fs in FEATURE_SETS:
            X = features[fs]
            rhos, r2s = [], []
            for train, test in folds:
                reg = factory().fit(X[train], y[train])
                p = reg.predict(X[test])
                rhos.append(spearmanr(y[test], p).statistic)
                r2s.append(r2_score(y[test], p))
            record("regression", model_name, fs, "spearman_rho", rhos)
            record("regression", model_name, fs, "r2", r2s)
            logger.info("regression     %-8s %-9s Spearman %.3f ± %.3f",
                        model_name, fs, np.mean(rhos), np.std(rhos, ddof=1))

    info = {
        "n_proteins": len(y),
        "threshold": threshold,
        "n_soluble": int(y_bin.sum()),
        "n_folds": n_folds,
        "seed": seed,
        "split": split_used,
        "n_clusters": int(len(set(groups))),
        "min_seq_id": MIN_SEQ_ID if split_used == "mmseqs2" else None,
        "embedding_dim": int(embeddings.shape[1]),
    }
    result = BenchmarkResult(pd.DataFrame(rows), oof, y_bin, y, embeddings, info)
    result.info["groups"] = groups
    result.info["ids"] = ids
    return result


# ----------------------------------------------------------------------- outputs

def _split_sentence(info) -> str:
    if info["split"] == "mmseqs2":
        return (f"Split: {info['n_folds']}-fold CV grouped by MMseqs2 clusters at "
                f"{100 * info['min_seq_id']:.0f}% sequence identity "
                f"({info['n_clusters']} clusters); no cluster spans train and test.")
    return (f"Split: {info['n_folds']}-fold RANDOM stratified CV. LIMITATION: MMseqs2 was "
            "not available, so homologous proteins can appear in both train and test "
            "and scores are likely optimistic.")


def to_markdown(result: BenchmarkResult) -> str:
    t, info = result.table, result.info

    def cell(task, model, fs, metric):
        r = t[(t.task == task) & (t.model == model) & (t.features == fs) & (t.metric == metric)]
        r = r.iloc[0]
        return f"{r['mean']:.3f} ± {r['std']:.3f}"

    lines = [
        "## Classification (soluble = eSOL label ≥ "
        f"{info['threshold']}; {info['n_soluble']}/{info['n_proteins']} positive)",
        "",
        "| Features | LogReg ROC-AUC | XGBoost ROC-AUC | LogReg PR-AUC | XGBoost PR-AUC |",
        "|---|---|---|---|---|",
    ]
    for fs in FEATURE_SETS:
        lines.append(f"| {FEATURE_LABELS[fs]} | {cell('classification', 'LogReg', fs, 'roc_auc')} | "
                     f"{cell('classification', 'XGBoost', fs, 'roc_auc')} | "
                     f"{cell('classification', 'LogReg', fs, 'pr_auc')} | "
                     f"{cell('classification', 'XGBoost', fs, 'pr_auc')} |")
    lines += [
        "",
        "## Regression (continuous eSOL solubility, 0-1)",
        "",
        "| Features | Ridge Spearman ρ | XGBoost Spearman ρ | Ridge R² | XGBoost R² |",
        "|---|---|---|---|---|",
    ]
    for fs in FEATURE_SETS:
        lines.append(f"| {FEATURE_LABELS[fs]} | {cell('regression', 'Ridge', fs, 'spearman_rho')} | "
                     f"{cell('regression', 'XGBoost', fs, 'spearman_rho')} | "
                     f"{cell('regression', 'Ridge', fs, 'r2')} | "
                     f"{cell('regression', 'XGBoost', fs, 'r2')} |")
    lines += [
        "",
        f"Values are mean ± SD across {info['n_folds']} folds (seed {info['seed']}). "
        + _split_sentence(info),
        "",
    ]
    return "\n".join(lines) + "\n" + paired_markdown(paired_comparison(t))


PAIRED_METRICS = [("classification", "roc_auc"), ("regression", "spearman_rho")]


def _fold_values(table, task, model, fs, metric) -> np.ndarray:
    r = table[(table.task == task) & (table.model == model)
              & (table.features == fs) & (table.metric == metric)].iloc[0]
    return np.array([float(v) for v in str(r["folds"]).split(";")])


def paired_comparison(table):
    """Per-fold paired differences of each feature set against the baseline.

    All feature sets are scored on the same folds, so fold k of one condition is
    paired with fold k of the other. Reports the mean and SD of the per-fold
    difference, how many folds the condition beat the baseline in, and a paired
    t-test p-value (with few folds, treat p as indicative only).
    """
    import pandas as pd
    from scipy.stats import ttest_rel

    rows = []
    for task, metric in PAIRED_METRICS:
        sub = table[(table.task == task) & (table.metric == metric)]
        for model in sub.model.unique():
            base = _fold_values(table, task, model, "baseline", metric)
            for fs in ("esm2", "combined"):
                other = _fold_values(table, task, model, fs, metric)
                d = other - base
                ok = ~np.isnan(d)
                p = ttest_rel(other[ok], base[ok]).pvalue if ok.sum() > 1 and d[ok].std() > 0 else np.nan
                rows.append({
                    "task": task, "metric": metric, "model": model,
                    "features": fs, "vs": "baseline",
                    "mean_diff": float(np.nanmean(d)),
                    "std_diff": float(np.nanstd(d, ddof=1)) if ok.sum() > 1 else np.nan,
                    "folds_won": int((d[ok] > 0).sum()), "n_folds": int(ok.sum()),
                    "paired_t_p": float(p),
                    "fold_diffs": ";".join(f"{v:+.4f}" for v in d),
                })
    return pd.DataFrame(rows)


def paired_markdown(paired) -> str:
    lines = [
        "## Paired per-fold comparison against the descriptor baseline",
        "",
        "| Metric | Model | Features | Per-fold difference | Mean ± SD | Folds won | Paired t p |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in paired.iterrows():
        diffs = ", ".join(f"{float(v):+.3f}" for v in r["fold_diffs"].split(";"))
        lines.append(
            f"| {r['metric']} | {r['model']} | {FEATURE_LABELS[r['features']]} | {diffs} | "
            f"{r['mean_diff']:+.3f} ± {r['std_diff']:.3f} | {r['folds_won']}/{r['n_folds']} | "
            f"{r['paired_t_p']:.3f} |")
    lines += [
        "",
        "Every condition is scored on the same folds, so differences are paired by fold. "
        "With this few folds the p-values are indicative only; the folds-won count is "
        "the more direct consistency check.",
        "",
    ]
    return "\n".join(lines)


# reference categorical palette (fixed order) and a single-hue sequential ramp
_SERIES = {"baseline": "#257de0", "esm2": "#f47230", "combined": "#00b894"}
_INK, _INK2, _GRID = "#191919", "#666666", "#e7e7e7"
_SEQ_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]


def _style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=_INK2, labelsize=8)
    ax.grid(color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_roc(result: BenchmarkResult, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    t = result.table
    models = ["LogReg", "XGBoost"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, model in zip(axes, models):
        ax.plot([0, 1], [0, 1], color="#c2c2c2", linewidth=1, linestyle="--")
        for fs in FEATURE_SETS:
            fpr, tpr, _ = roc_curve(result.y_bin, result.oof[(model, fs)])
            r = t[(t.task == "classification") & (t.model == model)
                  & (t.features == fs) & (t.metric == "roc_auc")].iloc[0]
            ax.plot(fpr, tpr, color=_SERIES[fs], linewidth=2,
                    label=f"{FEATURE_LABELS[fs]}  AUC {r['mean']:.3f} ± {r['std']:.3f}")
        _style_axes(ax)
        ax.set_title(model, color=_INK, fontsize=10, loc="left")
        ax.set_xlabel("False positive rate", color=_INK2, fontsize=9)
        ax.legend(loc="lower right", fontsize=7.5, frameon=False, labelcolor=_INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("True positive rate", color=_INK2, fontsize=9)
    split = "cluster-grouped (MMseqs2 30% id)" if result.info["split"] == "mmseqs2" \
        else "RANDOM split - homologs may leak"
    fig.suptitle(f"eSOL solubility ≥ {result.info['threshold']}: out-of-fold ROC curves, "
                 f"{result.info['n_folds']}-fold CV, {split}",
                 color=_INK, fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Curves pool out-of-fold predictions; AUC in legend is mean ± SD across folds.",
             color=_INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pca(result: BenchmarkResult, path: Path, seed: int = 42) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=seed)
    xy = pca.fit_transform(result.embeddings)
    ev = pca.explained_variance_ratio_ * 100
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQ_RAMP)
    order = np.argsort(result.y)  # draw the most soluble last
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sc = ax.scatter(xy[order, 0], xy[order, 1], c=result.y[order], cmap=cmap, vmin=0, vmax=1,
                    s=9, linewidths=0.3, edgecolors="white")
    _style_axes(ax)
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label("eSOL solubility (0-1)", color=_INK2, fontsize=8)
    cb.ax.tick_params(colors=_INK2, labelsize=7)
    cb.outline.set_visible(False)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)", color=_INK2, fontsize=9)
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)", color=_INK2, fontsize=9)
    ax.set_title(f"ESM-2 (35M) mean-pooled embeddings, PCA of {len(result.y)} eSOL proteins",
                 color=_INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(result: BenchmarkResult, outdir: str | Path, make_plots: bool = True) -> Dict[str, Path]:
    import pandas as pd

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {
        "csv": outdir / "benchmark_results.csv",
        "markdown": outdir / "benchmark_results.md",
        "info": outdir / "run_info.json",
        "clusters": outdir / "split_clusters.tsv",
    }
    table = result.table.copy()
    table["split"] = result.info["split"]
    table.to_csv(paths["csv"], index=False)
    paths["markdown"].write_text(to_markdown(result), encoding="utf-8")
    paths["paired"] = outdir / "paired_comparison.csv"
    paired_comparison(result.table).to_csv(paths["paired"], index=False)
    info = {k: v for k, v in result.info.items() if k not in ("groups", "ids")}
    paths["info"].write_text(json.dumps(info, indent=2))
    pd.DataFrame({"name": result.info["ids"], "cluster": result.info["groups"]}).to_csv(
        paths["clusters"], sep="\t", index=False)
    if make_plots:
        paths["roc"] = outdir / "roc_curves.png"
        paths["pca"] = outdir / "esm2_pca.png"
        plot_roc(result, paths["roc"])
        plot_pca(result, paths["pca"], seed=result.info["seed"])
    return paths


def main_benchmark(
    data: str = "data/esol/train.csv",
    outdir: str = "results",
    cache_dir: str = ".cache/esm",
    threshold: float = 0.5,
    n_folds: int = 5,
    seed: int = 42,
    split: str = "auto",
    mmseqs_bin: Optional[str] = None,
    batch_size: int = 8,
    limit: Optional[int] = None,
) -> BenchmarkResult:
    """Load data, embed (cached), cross-validate, write tables and figures."""
    from .esm_embeddings import embed_sequences

    df = load_esol(data)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=seed).reset_index(drop=True)
    emb = embed_sequences(df["name"].astype(str).tolist(), df["aa_seq"].tolist(),
                          cache_dir=cache_dir, batch_size=batch_size)
    result = run_benchmark(df, emb, threshold=threshold, n_folds=n_folds, seed=seed,
                           split=split, mmseqs_bin=mmseqs_bin)
    paths = write_outputs(result, outdir)
    import sys
    enc = sys.stdout.encoding or "utf-8"  # Windows consoles may not encode ≥ / ±
    print(to_markdown(result).encode(enc, errors="replace").decode(enc))
    for p in paths.values():
        print(f"Written: {p}")
    return result
