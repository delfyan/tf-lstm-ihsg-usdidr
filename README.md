# Can Transfer Function and LSTM Hybrids Beat a Random Walk? Ex-Ante Evidence from Daily Jakarta Composite Index Returns and the Rupiah Exchange Rate

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![statsmodels 0.15](https://img.shields.io/badge/statsmodels-0.15.0-150458)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/delfyan/tf-lstm-ihsg-usdidr/blob/main/TF_LSTM_IHSG_USDIDR.ipynb)

Official replication repository for the empirical study evaluating Box–Jenkins Transfer Function (ARIMAX) and Long Short-Term Memory (LSTM) hybrid models for daily Jakarta Composite Index (IHSG, `^JKSE`) return forecasting with USD/IDR exchange-rate (`IDR=X`) exogenous input.

**Authors:** Muhammad Karunia Akbar, Muhammad Irfan Kurniawan, Delfyan Ageng Anggoro, Cikal Abyakta Hanif, Zalfa Adhelia, Fadhil Rahman Saputra, and Ilham Ramadhani Imanulloh  
**Affiliation:** Department of Statistics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia

<p align="center">
  <img src="assets/02_split_diagram.png" alt="Chronological Train-Validation-Test Split and Rolling Refit Schedule" width="850">
</p>
<p align="center"><em>Chronological training / validation / out-of-sample test partition (70% / 10% / 20%) with expanding-window re-estimation every 20 trading days.</em></p>

---

## Table of Contents

1. [Overview & Research Questions](#overview--research-questions)
2. [Repository Structure](#repository-structure)
3. [Dataset Description](#dataset-description)
4. [Requirements & Installation](#requirements--installation)
5. [How to Run (In Order)](#how-to-run-in-order)
6. [Anti-Leakage Verification Suite](#anti-leakage-verification-suite)
7. [Empirical Results](#empirical-results)
8. [Methodological Disclosure & Limitations](#methodological-disclosure--limitations)
9. [References & Citation](#references--citation)
10. [License](#license)

---

## Overview & Research Questions

This repository investigates four empirical research questions under a strict *ex-ante*, expanding-window forecasting protocol:

1. **Dynamic Lag Structure:** What Box–Jenkins transfer-function order $(b, r, s)$ characterizes the dynamic effect of daily USD/IDR log returns on daily IHSG log returns?
2. **Residual Nonlinearity:** Do the transfer-function (ARIMAX) residuals still contain nonlinear dependence (tested via BDS, ARCH-LM, and squared-residual Ljung–Box diagnostics)?
3. **Forecasting Performance vs. Benchmarks:** Does combining a transfer function with an LSTM outperform the naive random-walk benchmark, as well as standalone ARIMA, ARIMAX, and LSTM models?
4. **Hybrid Architecture Comparison:** Between residual-based (**H1**) and transfer-function lag-selected (**H2**) hybrids, which formulation achieves superior out-of-sample accuracy?

### Models Evaluated

| Model | Architecture | One-Step-Ahead Forecast Equation |
| :--- | :--- | :--- |
| **Random walk** | Naive zero-return benchmark | $`\hat{y}_t = 0`$ |
| **ARIMA** | Univariate $`\text{ARMA}(p,q)`$ on IHSG returns | $`\hat{y}_t = \hat{y}_t^{\text{ARIMA}}`$ |
| **ARIMAX** | Box–Jenkins Transfer Function $`(b,r,s)`$ + ARMA noise | $`\hat{y}_t^{\text{ante}} = \hat{y}_t^{\text{post}} - \hat{\omega}_0 (x_t - \hat{x}_{t \mid t-1})`$ |
| **LSTM** | Standalone sequence LSTM on $`(y, x)`$ lags $`1 \dots L`$ | $`\hat{y}_t = f_{\text{LSTM}}(y_{t-1:t-L},\; x_{t-1:t-L})`$ |
| **H1** | Residual-correction hybrid (LSTM trained on ARIMAX errors) | $`\hat{y}_t = \hat{y}_t^{\text{ante}} + f_{\text{LSTM}}(e_{t-1:t-L},\; x_{t-1:t-L})`$ |
| **H2** | Feature-selected hybrid (LSTM restricted to TF-selected lags) | $`\hat{y}_t = f_{\text{LSTM}}(y_{t-1:t-p},\; x_{t-b:t-b-s})`$ |

Whenever $`b = 0`$, the unobserved contemporaneous exchange-rate return $`x_t`$ is replaced by its *ex-ante* forecast $`\hat{x}_{t \mid t-1}`$ generated from the prewhitening exchange-rate model, both during training and during test inference.

---

## Repository Structure

```text
tf-lstm-ihsg-usdidr/
├── TF_LSTM_IHSG_USDIDR.ipynb             # Complete executable English notebook (Sections 0–8, all outputs preserved)
├── results_tf_lstm/
│   ├── data/
│   │   ├── ihsg_raw.csv                  # Frozen Yahoo Finance snapshot: IHSG (^JKSE), 1,403 rows
│   │   ├── usd_idr_raw.csv               # Frozen Yahoo Finance snapshot: USD/IDR (IDR=X), 1,516 rows
│   │   └── README.md                     # Data dictionary, alignment protocol, and quality notes
│   └── summary.md                        # Programmatically generated summary of findings and limitations
├── assets/                               # Key diagnostic and evaluation figures rendered in this README
│   ├── 02_split_diagram.png
│   ├── 02_levels_and_returns.png
│   ├── 03_ccf_prewhitened.png
│   ├── 03_impulse_response_model.png
│   ├── 06_actual_vs_forecast_levels.png
│   ├── 06_cumulative_errors.png
│   └── 06_seed_boxplot.png
├── REFERENCES.md                         # Methodological and empirical literature references
├── requirements.txt                      # Core package versions matching the experimental environment
├── .gitignore                            # Excludes intermediate .npz caches and regenerable local outputs
├── CITATION.cff                          # Machine-readable academic citation metadata
├── LICENSE                               # MIT License
└── README.md                             # Project documentation and ordered execution guide
```

> **Generated Artifacts on Execution:** Running the notebook populates `results_tf_lstm/tables/` (all CSV and LaTeX tables), `results_tf_lstm/figures/` (300 dpi PNG figures), `results_tf_lstm/locked_config.json` (locked hyperparameters), `results_tf_lstm/linear_forecasts.csv`, `results_tf_lstm/test_forecasts.csv`, and an intermediate resumable cache in `results_tf_lstm/cache/` (git-ignored).

---

## Dataset Description

Frozen raw closing-price CSV snapshots are stored under [`results_tf_lstm/data/`](results_tf_lstm/data/README.md) so that running the notebook reproduces the exact numerical results reported in the paper without relying on live Yahoo Finance revisions.

| Series | Source & Ticker | Raw Observations | Date Coverage | Alignment Rule |
| :--- | :--- | :---: | :---: | :--- |
| **IHSG** | Yahoo Finance (`^JKSE`) | 1,403 | `2021-01-04` – `2026-10-30` | Exchange calendar reference |
| **USD/IDR** | Yahoo Finance (`IDR=X`) | 1,516 | `2021-01-01` – `2026-10-30` | Left-joined to IHSG; 1 missing day (`2025-04-21`) forward-filled |

After transforming prices into continuously compounded log returns ($`y_t = \ln \text{IHSG}_t - \ln \text{IHSG}_{t-1}`$, $`x_t = \ln \text{USD/IDR}_t - \ln \text{USD/IDR}_{t-1}`$) and dropping the initial boundary rows lacking $`x_{t-1}`$, the working sample consists of **1,401 daily return observations** (`2021-01-06` – `2026-10-30`), partitioned chronologically into:

- **Training set (70.0%):** 980 days (`2021-01-06` – `2025-01-20`)
- **Validation set (10.0%):** 140 days (`2025-01-21` – `2025-09-01`)
- **Out-of-sample test set (20.1%):** 281 days (`2025-09-02` – `2026-10-30`)

---

## Requirements & Installation

The published results were produced with **Python 3.12.3**, **statsmodels 0.15.0**, **TensorFlow 2.22.1**, and **yfinance 1.9.0** on a standard CPU runtime (no GPU required due to compact LSTM layer widths of 8–32 units).

```bash
# 1. Clone the repository
git clone https://github.com/delfyan/tf-lstm-ihsg-usdidr.git
cd tf-lstm-ihsg-usdidr

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run (In Order)

All modeling, anti-leakage self-checks, statistical hypothesis tests, and robustness analyses are self-contained inside a single master notebook: **`TF_LSTM_IHSG_USDIDR.ipynb`**. Execute all cells **strictly in order** (*Section 0 → Section 8*) from the repository root so that Section 1 automatically loads the frozen CSV snapshots in `results_tf_lstm/data/`.

### Option A: Local Execution (Recommended for Exact Offline Reproduction)

```bash
jupyter notebook TF_LSTM_IHSG_USDIDR.ipynb
```

Inside Jupyter, select **Kernel → Restart & Run All** to run every section sequentially:

| Step | Notebook Section | Cells | Description | Key Outputs Generated | Approx. CPU Time (Cold Run) |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **1** | **Section 0: Configuration** | 1–5 | Verifies packages, locks switches (`FAST_MODE = False`, `RUN_ROBUSTNESS = True`, `CORRECT_FX_SPIKES = False`), initializes output folders and plot styles. | Directory scaffold under `results_tf_lstm/` | < 0.1 min |
| **2** | **Section 1: Data** | 6–11 | Loads frozen `ihsg_raw.csv` and `usd_idr_raw.csv` (falls back to Yahoo Finance if absent), performs causal *left join* + forward-fill, diagnoses holiday gaps, extreme returns, and FX spikes. | `01_row_counts.*`, `01_calendar_gaps.*`, `01_extreme_returns.*` | < 0.1 min |
| **3** | **Section 2: Data Split & Exploration** | 12–14 | Splits 1,401 returns chronologically (70/10/20), computes split-level descriptive statistics, and generates timeline & series figures. | `02_split.*`, `02_descriptives.*`, `02_split_diagram.png`, `02_levels_and_returns.png` | < 0.1 min |
| **4** | **Section 3: Transfer Function Identification** | 15–33 | Runs ADF/KPSS, ACF/PACF, white-noise prewhitening of USD/IDR, prewhitened CCF, bidirectional Granger causality, AICc grid search over $(b,r,s)$ with adequacy filtering, MLE estimation, IRF, and BDS/ARCH-LM residual tests (training set only). | `03_stationarity.*`, `03_fx_model.*`, `03_tf_orders.*`, `03_candidate_adequacy.*`, `03_arimax.*`, `03_diagnostics.*`, diagnostic PNGs | ~0.9 min |
| **5** | **Section 4: Rolling ARIMAX Forecasts** | 34–37 | Produces expanding-window *ex-ante* and *ex-post* ARIMAX and ARIMA forecasts (refit every 20 days) and executes **Self-Check 1**. | `linear_forecasts.csv` | ~0.5 min |
| **6** | **Section 5: LSTM and the Two Hybrids** | 38–46 | Builds masked lag windows, runs **Self-Checks 2, 4, 6**, tunes LSTM/H1/H2 on validation set (3 seeds), locks best configs to JSON, runs **Self-Checks 3, 5, 7**, and computes 10-seed rolling test forecasts (refit every 20 days). | `locked_config.json`, `05_tuning_*.*`, `test_forecasts.csv`, `.npz` cache in `cache/` | ~15.8 min |
| **7** | **Section 6: Test Set Evaluation** | 47–53 | Computes return and level metrics across 10 seeds, Holm-adjusted Diebold–Mariano (HLN) tests, nested Clark–West tests, *ex-ante* vs. *ex-post* comparison, and evaluation figures. | `06_test_metrics.*`, `06_diebold_mariano.*`, `06_clark_west.*`, `06_*.png` | ~0.1 min |
| **8** | **Section 7: Robustness Checks** | 54–59 | Evaluates 5-day direct cumulative horizon ($`h=5`$) with multi-step verification check, outlier-excluded test set ($`\lvert y_t \rvert \le 5\sigma_{\text{train}}`$), and split-half test subperiods. | `07_horizon5*.*`, `07_no_outliers*.*`, `07_first_half*.*`, `07_second_half*.*`, `07_summary.*` | ~7.5 min |
| **9** | **Section 8: Summary of Findings** | 60–64 | Compiles automated findings and limitations into `summary.md`, asserts all 8 self-checks passed, lists all outputs, and optionally exports a ZIP archive on Colab. | `summary.md` | < 0.1 min |

- **Total cold-run runtime (CPU):** ~24.8 minutes (~3.6 minutes when reusing cached `.npz` models in `results_tf_lstm/cache/`).
- **Quick verification run (~1–2 minutes):** Set `FAST_MODE = True` in Section 0 (Cell 4). Fast-mode artifacts are isolated in `results_tf_lstm/fast_mode/` so they never overwrite full results.
- **Resumable execution:** Completed LSTM runs are hashed by input data and hyperparameters inside `results_tf_lstm/cache/`; re-running after an interruption skips completed trainings automatically.

### Option B: Google Colab

1. Click the **Open in Colab** badge at the top of this README, or clone the repository inside a Colab cell so the frozen CSV snapshots are loaded locally:
   ```bash
   !git clone https://github.com/delfyan/tf-lstm-ihsg-usdidr.git
   %cd tf-lstm-ihsg-usdidr
   ```
2. *(Optional)* Set `SAVE_TO_DRIVE = True` in Cell 4 to persist `results_tf_lstm/cache/` across Colab session timeouts.
3. Click **Runtime → Run all** (CPU runtime is sufficient).

---

## Anti-Leakage Verification Suite

The notebook embeds **8 automated self-checks** that assert strict *ex-ante* integrity prior to compiling final conclusions:

| # | Automated Self-Check | Verified Property | Result |
| :---: | :--- | :--- | :---: |
| 1 | ARIMAX leakage | Replacing $`y_{t_0:}`$ and $`x_{t_0:}`$ with random noise leaves *ex-ante* forecasts $`\le t_0`$ unchanged (max diff $`< 10^{-17}`$) | **PASSED** |
| 2 | LSTM input leakage | Input windows for day $`t`$ strictly index $`\le t-1`$ and are invariant to perturbing day $`t`$ | **PASSED** |
| 3 | Test data alignment | All 6 models yield finite, uniquely aligned forecasts across all 281 out-of-sample test dates | **PASSED** |
| 4 | Scalers fitted on training data only | `StandardScaler` parameters are invariant to corrupting features/targets from the refit origin onward | **PASSED** |
| 5 | Retraining schedule | Training targets strictly satisfy $`t_{\text{last}} + h - 1 = o - 1`$ for both $`h=1`$ and $`h=5`$ | **PASSED** |
| 6 | LSTM learns an artificial signal | Positive control confirms the compact LSTM beats the mean forecast (RMSE ratio `0.534` $`< 0.90`$) on a learnable nonlinear signal | **PASSED** |
| 7 | LSTM forecast leakage | Full end-to-end ARIMAX → scaling → LSTM forecast at $`t_0`$ shows `0.0` difference under future perturbation | **PASSED** |
| 8 | Additional: cumulative forecasts | Vectorized dynamic $`h`$-step transfer-function formula matches `statsmodels.forecast()` to $`< 10^{-18}`$ | **PASSED** |

---

## Empirical Results

### 1. Transfer Function Identification (Training Data)

- **Exchange-Rate Input Model:** `AR lags [10, 11], MA lags [1, 2]` with constant — Ljung–Box residual p-values at lags 12, 20, and 24 are `0.351`, `0.385`, and `0.453` (passes white-noise adequacy).
- **Selected Transfer Function:** $`(b, r, s) = (0, 0, 3)`$ with `ARMA(0, 1)` noise (`AICc = -6725.980`; passes Ljung–Box lags 12 & 24 [`p = 0.073`, `0.299`] and residual–input CCF portmanteau lags 12 & 24 [`p = 0.096`, `0.340`]). Equivalent AICc candidates $`(0, 1, 0)`$ and $`(0, 1, 1)`$ failed lag-12 Ljung–Box adequacy.
- **Estimated Effects:** Same-day coefficient $`\hat{\omega}_0 = -0.1430`$ ($`p = 0.007`$); cumulative long-run gain $`= -0.3852`$ (95% CI $`[-0.6233,\; -0.1471]`$). However, the joint likelihood-ratio test for lagged exchange-rate terms ($`\text{lag} \ge 1`$) is not statistically significant at the 5% level ($`\text{LR} = 6.746`$, $`\text{df} = 3`$, $`p = 0.080`$).
- **Residual Diagnostics:** Jarque–Bera ($`p < 0.001`$), BDS dimensions 2–5 (all $`p < 0.001`$), ARCH-LM lag 10 ($`p < 0.001`$), and Ljung–Box on squared residuals ($`p < 0.001`$) reject i.i.d. residuals, pointing to conditional volatility clustering (ARCH effects) that can trigger BDS rejections without implying forecastable conditional-mean dynamics.

### 2. Main Out-of-Sample Test Accuracy ($`h = 1`$, 281 Test Days)

Neural model metrics are reported as mean $`\pm`$ standard deviation across 10 independent random seeds (locked validation configs: `units = 8`, `dropout = 0.2`, `epochs = 1`; `L = 5` for LSTM/H1 and `L = 4` for H2).

| Model | RMSE (Return) | MAE (Return) | Dir. Acc. (%) | RMSE (Level) | MAE (Level) | MAPE (%) | MASE | MASE / Naive | RMSE Gain vs. RW (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random walk** | **0.017384** | **0.011422** | — | **116.09** | **79.08** | **1.15** | **1.9396** | **1.0000** | **0.00** |
| **ARIMA** | 0.017404 | 0.011443 | 51.96 | 116.19 | 79.23 | 1.15 | 1.9433 | 1.0019 | −0.11 |
| **H2** | 0.017454 ± 0.000079 | 0.011475 ± 0.000080 | 49.57 ± 2.56 | 116.55 ± 0.41 | 79.45 ± 0.49 | 1.15 ± 0.01 | 1.9486 ± 0.0119 | 1.0046 | −0.40 |
| **ARIMAX** | 0.017463 | 0.011506 | 49.47 | 116.55 | 79.67 | 1.16 | 1.9541 | 1.0074 | −0.45 |
| **LSTM** | 0.017490 ± 0.000152 | 0.011520 ± 0.000087 | 49.96 ± 2.06 | 116.75 ± 1.03 | 79.78 ± 0.57 | 1.16 ± 0.01 | 1.9566 ± 0.0141 | 1.0088 | −0.61 |
| **H1** | 0.017569 ± 0.000176 | 0.011592 ± 0.000099 | 47.65 ± 1.82 | 117.21 ± 1.23 | 80.27 ± 0.64 | 1.17 ± 0.01 | 1.9689 ± 0.0157 | 1.0151 | −1.07 |

- **Diebold–Mariano (HLN, Holm-adjusted $`\alpha = 0.05`$):** Under both squared and absolute loss, **no model significantly outperforms the naive random walk**, neither hybrid significantly outperforms its constituent benchmarks, and there is no statistically significant difference between **H1** and **H2** ($`p_{\text{Holm}} = 0.196`$ squared; $`p_{\text{Holm}} = 0.120`$ absolute).
- **Clark–West Nested Tests:** ARIMAX fails to improve upon Random walk ($`CW = -1.8841`$, $`p = 0.9702`$) or nested $`\text{ARIMA}(0,0,1)`$ ($`CW = -1.9351`$, $`p = 0.9735`$).
- ***Ex-Post* Diagnostic:** Even when using actual realized same-day USD/IDR returns (*ex-post*), ARIMAX attains return RMSE `0.017384` vs. `0.017463` *ex-ante* ($`DM = -1.016`$, $`p = 0.311`$).

<p align="center">
  <img src="assets/06_cumulative_errors.png" alt="Cumulative Squared Error Difference vs Random Walk" width="800">
</p>
<p align="center">
  <img src="assets/06_seed_boxplot.png" alt="Test RMSE of Returns Across 10 Seeds" width="680">
</p>

### 3. Robustness Summary

| Analysis | Smallest RMSE | ARIMAX vs. RW (%) | LSTM vs. RW (%) | H1 vs. RW (%) | H2 vs. RW (%) | Significant Tests (Holm 5%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Main analysis ($`h=1`$, 281 days)** | Random walk | −0.45 | −0.61 | −1.07 | −0.40 | 0 / 24 *(0 hybrid wins)* |
| **Without outliers ($`\lvert y_t \rvert \le 0.0392`$, 270 days)** | Random walk | −0.57 | −0.92 | −1.48 | −0.63 | 0 / 24 *(0 hybrid wins)* |
| **First half of test data (140 days)** | ARIMA (+0.16%) | −0.08 | −0.47 | −0.56 | −0.29 | 0 / 24 *(0 hybrid wins)* |
| **Second half of test data (141 days)** | Random walk | −0.62 | −0.67 | −1.29 | −0.46 | 5 / 24 *(RW beats ARIMAX & H1; LSTM beats H1; 0 hybrid wins)* |
| **5-day horizon ($`h=5`$, 277 origins)** | Random walk | −0.09 | −0.77 | −1.42 | −0.49 | 0 / 24 *(0 hybrid wins)* |

> *Sign note:* Values above show percentage RMSE **gain** over the random walk ($`100 \times (1 - \text{RMSE}/\text{RMSE}_{\text{RW}})`$, where negative values denote larger error than RW), matching the notebook output. Table XVI(b) of the accompanying paper reports the equivalent percentage RMSE **change** with the opposite sign.

---

## Methodological Disclosure & Limitations

1. **Bidirectional Feedback:** Granger causality ($p < 0.001$) and prewhitened CCF negative lags (`[-19, -11, -4, -2, -1]`) indicate feedback from IHSG returns to subsequent USD/IDR returns. The unidirectional transfer-function assumption is therefore not strictly satisfied, and parameter estimates describe predictive rather than structural causal effects.
2. **Data-Driven Prewhitening Lags:** The exchange-rate model (`AR lags [10, 11], MA lags [1, 2]`) passes Ljung–Box diagnostics, but its sparse AR lags were chosen empirically from residual autocorrelations, rendering post-selection p-values optimistic.
3. **Yahoo Finance Exchange-Rate Data Artifacts:** Yahoo Finance FX daily bar timestamps can shift relative to Indonesia Stock Exchange closing hours and contain isolated single-day spikes (e.g., `2025-06-12` recorded at `15,778` vs. Bank Indonesia JISDOR `16,237`), which are intentionally left uncorrected to preserve *ex-ante* validity.
4. **Iterative Specification Refinement:** Because an initial prototype and exploratory rapid-mode checks (LightGBM, NBEATSx, alternative date spans, and Bank Indonesia JISDOR) were examined prior to locking this final protocol, the out-of-sample test set is not strictly unseen; all formal hypothesis tests nevertheless consistently report null gains over the naive random walk.

---

## References & Citation

The full list of methodological and empirical literature references supporting this notebook is maintained in [`REFERENCES.md`](REFERENCES.md).

If you use this code or dataset snapshot in your research, please cite it using GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or the BibTeX entry below:

```bibtex
@misc{akbar2026tflstmihsg,
  author       = {Akbar, Muhammad Karunia and Kurniawan, Muhammad Irfan and Anggoro, Delfyan Ageng and Hanif, Cikal Abyakta and Adhelia, Zalfa and Saputra, Fadhil Rahman and Imanulloh, Ilham Ramadhani},
  title        = {Can Transfer Function and LSTM Hybrids Beat a Random Walk? Ex-Ante Evidence from Daily Jakarta Composite Index Returns and the Rupiah Exchange Rate},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/delfyan/tf-lstm-ihsg-usdidr}}
}
```

---

## License

This project is released under the **[MIT License](LICENSE)**.
