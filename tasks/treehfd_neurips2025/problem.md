# Problem Statement: Tree Ensemble Explainability via Hoeffding Functional Decomposition (TreeHFD)

## 1. Reference SOTA Baseline Paper & Codebase
- **Paper**: Clément Bénard (2025), *"Tree Ensemble Explainability through the Hoeffding Functional Decomposition and TreeHFD Algorithm"*, **NeurIPS 2025** (Table 12, ScientistTwo Appendix A.1).
- **Official Codebase**: `code/treehfd/` (`ThalesGroup/treehfd` v1.4.3), invoked via `code/baseline.py`.

Given a fitted gradient boosted tree ensemble $f(x) = \sum_{t=1}^T f_t(x)$ (XGBoost regressor) and training data $X \in \mathbb{R}^{n \times d}$ with **dependent** input features, TreeHFD computes a second-order Hoeffding Functional Decomposition (HFD):
$$f(x) \approx \eta_0 + \sum_{j=1}^d g_j(x_j) + \sum_{(j,k) \in \mathcal{I}} g_{j,k}(x_j, x_k)$$
subject to zero-mean ($\mathbb{E}[g_j(X_j)] = 0$, $\mathbb{E}[g_{j,k}(X_j, X_k)] = 0$) and hierarchical orthogonality ($\mathbb{E}[g_{j,k}(X_j, X_k) \mid X_j] = 0$ and $\mathbb{E}[g_{j,k}(X_j, X_k) \mid X_k] = 0$) constraints.

For each tree $t$ independently, `TreeHFD` constructs Cartesian tree partitions (`cartesian_partition.py`), builds a single stacked dense-to-sparse least-squares system (`optimization_matrix.py`) combining soft hierarchical orthogonality constraints, soft zero-mean constraints, and residual variance minimization, and solves it via `scipy.sparse.linalg.lsqr` (`tree.py`).

## 2. Benchmark Suite (`code/dataset.py` & `code/evaluate.py`)
Evaluated deterministically across 4 diverse tabular regression regimes (seeds `(0, 1)`):
- **Subset regimes (2)**:
  1. `correlated_nonlinear`: Official Bénard (2025) dependent Gaussian ($\rho=0.5$, $d=6$) with $\sin(2\pi x_0) + x_0 x_1 + x_2 x_3$.
  2. `strong_collinear`: Strongly collinear inputs ($\rho=0.85$, $d=8$) with nonlinear main effects and pairwise interactions, stressing sparse 2D cells and hierarchical orthogonality.
- **Full-set regimes (all 4)**:
  1. `correlated_nonlinear`
  2. `strong_collinear`
  3. `high_order_mix`: Mixed 2nd + 3rd order interactions ($\rho=0.6$, $d=7$, deeper trees `max_depth=6`).
  4. `diabetes_real`: Real `sklearn.datasets.load_diabetes` clinical regression ($d=10$, small sample size $N_{\text{tr}}=309$).

## 3. Immutable Evaluation Protocol (`code/evaluate.py` — DO NOT MODIFY)
Evaluated strictly on held-out `(X_test, y_test, xgb_pred_test)` without test leakage:
- **`resid_nmse` ($\downarrow$)**: Normalized MSE between XGBoost predictions and the HFD decomposition $\frac{\text{MSE}(f_{\text{xgb}}, f_{\text{hfd}})}{\text{Var}(f_{\text{xgb}})}$.
- **`ortho_violation` ($\downarrow$)**: Out-of-sample average of zero-mean violation and quantile-binned hierarchical orthogonality violation $\mathbb{E}[g_{j,k}(X_j, X_k) \mid X_j], \mathbb{E}[g_{j,k}(X_j, X_k) \mid X_k]$, normalized by $\text{std}(f_{\text{xgb}})$.
- **`test_r2` ($\uparrow$)**: Out-of-sample $R^2$ of the explainable HFD surrogate against ground-truth `y_test`.
- **`fit_time_sec` ($\downarrow$)**: Wall-clock decomposition fitting time in seconds.

## 4. Authoritative SOTA Baseline Reference Results (`baseline.py --mode full`, 2 seeds)
| Regime | `resid_nmse` ↓ | `ortho_violation` ↓ | `test_r2` ↑ | `fit_time_sec` ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `correlated_nonlinear` | 0.007458 | 0.004598 | 0.867935 | 0.6148 |
| `strong_collinear` | 0.003967 | 0.002344 | 0.872299 | 0.7395 |
| `high_order_mix` | 0.016285 | 0.004263 | 0.864640 | 1.1119 |
| `diabetes_real` | 0.023787 | 0.007502 | 0.450802 | 0.1926 |
| **Full Average** | **0.012874** | **0.004677** | **0.763919** | **0.6647** |

## 5. Scientific Objective
Design a **novel, mathematically principled methodological improvement** over TreeHFD (fitted strictly on `(xgb_model, X_train)` with zero test leakage and unmodified `dataset.py`/`evaluate.py`/`treehfd/`) that holistically improves functional decomposition quality (lower `resid_nmse` and/or `ortho_violation`, preserved or higher `test_r2`, and competitive or faster `fit_time_sec`) across all 4 regimes.
