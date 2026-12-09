# Problem Statement: Post-Hoc Multiclass Probability Calibration under Distribution Shift and Class Imbalance

## 1. Reference Baseline Method
**Method**: Global Temperature Scaling (Guo et al., ICML 2017, *"On Calibration of Modern Neural Networks"*).

Given a trained multiclass classifier producing raw logits $z(x) \in \mathbb{R}^K$ and a held-out calibration (validation) set $\mathcal{D}_{\text{cal}} = \{(x_i, z_i, y_i)\}_{i=1}^{N_{\text{cal}}}$, Global Temperature Scaling learns a single positive scalar $T > 0$ by minimizing validation Negative Log-Likelihood (NLL):
$$T^* = \arg\min_{T > 0} -\frac{1}{N_{\text{cal}}} \sum_{i=1}^{N_{\text{cal}}} \log \text{softmax}\left(\frac{z_i}{T}\right)_{y_i}$$
At test time, calibrated probabilities are given by $\hat{p}(x) = \text{softmax}(z(x) / T^*)$.

## 2. Benchmark Suite (`code/dataset.py` & `code/evaluate.py`)
The benchmark evaluates post-hoc calibrators across **6 diverse multiclass regimes** (each evaluated over 3 fixed random seeds, with strict separation of `train`, `cal`, and `test` splits):
- **Subset benchmarks (2 regimes, used for rapid subset screening)**:
  1. `clean_iid`: Standard IID multiclass classification with overconfident neural/logistic logits.
  2. `cov_shift`: Test distribution exhibits covariate shift (input norm / feature shift causing region-dependent miscalibration).
- **Full-set benchmarks (all 6 regimes)**:
  1. `clean_iid`
  2. `cov_shift`
  3. `long_tail`: Severe class imbalance where minority classes suffer strong class-dependent logit bias and under/over-confidence.
  4. `heteroscedastic`: Feature-dependent input noise causing high-uncertainty samples to be severely overconfident while easy samples are well-calibrated.
  5. `label_noise`: Classifier trained with asymmetric label noise producing non-uniform logit distortion across classes.
  6. `digits_shift`: Real `sklearn.datasets.load_digits` features with test-time Gaussian perturbation shift.

## 3. Evaluation Protocol (IMMUTABLE)
Evaluated by `code/evaluate.py` (which MUST NOT be modified):
- **ECE** ($\downarrow$): 15-bin Expected Calibration Error (lower is better).
- **Macro-ECE** ($\downarrow$): Average per-class ECE across all $K$ classes (captures minority-class calibration).
- **NLL** ($\downarrow$): Test Negative Log-Likelihood.
- **Brier** ($\downarrow$): Multiclass Brier Score.
- **Accuracy** ($\uparrow$): Top-1 classification accuracy (must not severely degrade relative to baseline).

## 4. Authoritative SOTA Baseline Reference Results (Global Temperature Scaling, 3 seeds)
Reproduced deterministically via `baseline.py --mode full`:

| Regime | ECE ↓ | Macro-ECE ↓ | NLL ↓ | Brier ↓ | Accuracy ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean_iid` | 0.054291 | 0.028170 | 0.478075 | 0.246286 | 0.837667 |
| `cov_shift` | 0.064108 | 0.035053 | 0.710311 | 0.334937 | 0.772000 |
| `long_tail` | 0.034456 | 0.049767 | 0.596430 | 0.316249 | 0.771212 |
| `heteroscedastic` | 0.054780 | 0.030677 | 0.560072 | 0.267468 | 0.823333 |
| `label_noise` | 0.069359 | 0.043422 | 0.681319 | 0.332018 | 0.780667 |
| `digits_shift` | 0.118958 | 0.035486 | 0.965464 | 0.401257 | 0.730036 |
| **Full Average** | **0.065992** | **0.037096** | **0.665278** | **0.316369** | **0.785819** |

## 5. Scientific Objective
Design a **novel, principled, post-hoc calibration method** (fitted strictly on `cal` split using `X_cal, logits_cal, y_cal`, with zero test leakage and modest runtime overhead) that holistically outperforms Global Temperature Scaling across the 6-regime full benchmark, with clean component-level ablation attribution.
