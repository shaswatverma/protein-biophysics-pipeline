## Classification (soluble = eSOL label ≥ 0.5; 1135/2481 positive)

| Features | LogReg ROC-AUC | XGBoost ROC-AUC | LogReg PR-AUC | XGBoost PR-AUC |
|---|---|---|---|---|
| Biophysical descriptors (6) | 0.789 ± 0.029 | 0.812 ± 0.019 | 0.772 ± 0.039 | 0.781 ± 0.028 |
| ESM-2 embedding (480) | 0.797 ± 0.011 | 0.814 ± 0.018 | 0.772 ± 0.023 | 0.790 ± 0.026 |
| Descriptors + ESM-2 (486) | 0.802 ± 0.008 | 0.835 ± 0.016 | 0.775 ± 0.021 | 0.808 ± 0.025 |

## Regression (continuous eSOL solubility, 0-1)

| Features | Ridge Spearman ρ | XGBoost Spearman ρ | Ridge R² | XGBoost R² |
|---|---|---|---|---|
| Biophysical descriptors (6) | 0.550 ± 0.045 | 0.602 ± 0.029 | 0.271 ± 0.046 | 0.366 ± 0.034 |
| ESM-2 embedding (480) | 0.563 ± 0.015 | 0.604 ± 0.030 | 0.258 ± 0.034 | 0.362 ± 0.033 |
| Descriptors + ESM-2 (486) | 0.575 ± 0.019 | 0.652 ± 0.035 | 0.276 ± 0.038 | 0.428 ± 0.046 |

Values are mean ± SD across 5 folds (seed 42). Split: 5-fold CV grouped by MMseqs2 clusters at 30% sequence identity (2176 clusters); no cluster spans train and test.

## Paired per-fold comparison against the descriptor baseline

| Metric | Model | Features | Per-fold difference | Mean ± SD | Folds won | Paired t p |
|---|---|---|---|---|---|---|
| roc_auc | LogReg | ESM-2 embedding (480) | +0.024, +0.040, +0.005, -0.017, -0.013 | +0.008 ± 0.024 | 3/5 | 0.511 |
| roc_auc | LogReg | Descriptors + ESM-2 (486) | +0.034, +0.041, +0.013, -0.012, -0.010 | +0.013 ± 0.025 | 3/5 | 0.295 |
| roc_auc | XGBoost | ESM-2 embedding (480) | -0.008, +0.012, +0.017, -0.014, +0.003 | +0.002 ± 0.013 | 3/5 | 0.753 |
| roc_auc | XGBoost | Descriptors + ESM-2 (486) | +0.025, +0.025, +0.031, +0.013, +0.021 | +0.023 ± 0.007 | 5/5 | 0.002 |
| spearman_rho | Ridge | ESM-2 embedding (480) | +0.040, +0.055, +0.025, -0.024, -0.030 | +0.013 ± 0.038 | 3/5 | 0.478 |
| spearman_rho | Ridge | Descriptors + ESM-2 (486) | +0.057, +0.056, +0.045, -0.016, -0.018 | +0.025 ± 0.038 | 3/5 | 0.220 |
| spearman_rho | XGBoost | ESM-2 embedding (480) | -0.017, +0.016, +0.042, -0.026, -0.007 | +0.002 ± 0.028 | 2/5 | 0.902 |
| spearman_rho | XGBoost | Descriptors + ESM-2 (486) | +0.055, +0.030, +0.073, +0.031, +0.060 | +0.050 ± 0.019 | 5/5 | 0.004 |

Every condition is scored on the same folds, so differences are paired by fold. With this few folds the p-values are indicative only; the folds-won count is the more direct consistency check.
