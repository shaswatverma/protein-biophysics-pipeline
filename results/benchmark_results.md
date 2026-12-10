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
