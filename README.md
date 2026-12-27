# Hybrid Transfer Function–LSTM Models for IHSG Return Forecasting with USD/IDR Exogenous Input

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22.1-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![statsmodels 0.15](https://img.shields.io/badge/statsmodels-0.15.0-150458)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/delfyan/tf-lstm-ihsg-usdidr/blob/main/TF_LSTM_IHSG_2021_hasil_penuh.ipynb)

Official replication repository for the empirical study evaluating Box–Jenkins Transfer Function (ARIMAX) and Long Short-Term Memory (LSTM) hybrid models for daily Jakarta Composite Index (IHSG, `^JKSE`) return forecasting with USD/IDR exchange-rate (`IDR=X`) exogenous input.

**Authors:** Muhammad Karunia Akbar, Ilham Ramadhani Imanulloh, Delfyan Ageng Anggoro, Zalfa Adhelia, Fadhil Rahman, Cikal Abyakta Hanif, and Irfan Kurniawan.

<p align="center">
  <img src="assets/02_diagram_split.png" alt="Chronological Train-Validation-Test Split and Rolling Refit Schedule" width="850">
</p>
<p align="center"><em>Chronological train / validation / out-of-sample test partition (70% / 10% / 20%) with expanding-window re-estimation every 20 trading days.</em></p>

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
9. [Citation](#citation)
10. [License](#license)

---

## Overview & Research Questions

This repository investigates four empirical research questions under a strict *ex-ante*, expanding-window forecasting design:

1. **Dynamic Lag Structure:** What Box–Jenkins transfer-function order $(b, r, s)$ characterizes the dynamic effect of daily USD/IDR log returns on daily IHSG log returns?
2. **Residual Nonlinearity:** Do the residuals of an adequate transfer-function (ARIMAX) model retain nonlinear dependence (tested via BDS, ARCH-LM, and squared-residual Ljung–Box diagnostics)?
3. **Forecasting Performance vs. Benchmarks:** Do hybrid transfer-function–LSTM models outperform the naive random-walk benchmark, as well as standalone ARIMA, ARIMAX, and LSTM models?
4. **Hybrid Architecture Comparison:** Between residual-based (**H1**) and transfer-function lag-selected (**H2**) hybrids, which formulation achieves superior out-of-sample accuracy?

### Hybrid Formulations Evaluated

| Model | Architecture | One-Step-Ahead Forecast Equation |
| :--- | :--- | :--- |
| **Random Walk** | Naive zero-return benchmark | $\hat{y}_t = 0$ |
| **ARIMA** | Univariate ARMA$(p,q)$ on IHSG returns | $\hat{y}_t = \hat{y}_t^{\text{ARIMA}}$ |
| **ARIMAX** | Box–Jenkins Transfer Function $(b,r,s)$ + ARMA noise | $\hat{y}_t^{\text{ante}} = \hat{y}_t^{\text{post}} - \hat{\omega}_0 (x_t - \hat{x}_{t \mid t-1})$ |
| **LSTM** | Standalone sequence LSTM on $(y, x)$ lags $1\dots L$ | $\hat{y}_t = f_{\text{LSTM}}(y_{t-1:t-L},\; x_{t-1:t-L})$ |
| **H1 (C2)** | Residual-correction hybrid (LSTM trained on ARIMAX errors) | $\hat{y}_t = \hat{y}_t^{\text{ante}} + f_{\text{LSTM}}(e_{t-1:t-L},\; x_{t-1:t-L})$ |
| **H2 (C1)** | Feature-selected hybrid (LSTM restricted to TF-selected lags) | $\hat{y}_t = f_{\text{LSTM}}(y_{t-1:t-p},\; x_{t-b:t-b-s})$ |

Whenever $b = 0$, the unobserved contemporaneous exchange-rate return $x_t$ is replaced by its *ex-ante* forecast $\hat{x}_{t|t-1}$ generated from the prewhitening exchange-rate model, both during training and during test inference.

---

## Repository Structure

```text
tf-lstm-ihsg-usdidr/
├── TF_LSTM_IHSG_2021_hasil_penuh.ipynb   # Complete executable notebook (Sections 0–8, all outputs preserved)
├── hasil_tf_lstm_2021/
│   ├── data/
│   │   ├── ihsg_mentah.csv               # Frozen Yahoo Finance snapshot: IHSG (^JKSE), 1,403 rows
│   │   ├── kurs_mentah.csv               # Frozen Yahoo Finance snapshot: USD/IDR (IDR=X), 1,516 rows
│   │   └── README.md                     # Data dictionary, alignment protocol, and quality notes
│   └── ringkasan.md                      # Structured summary of empirical findings and limitations
├── assets/                               # Key diagnostic and evaluation figures rendered in this README
│   ├── 02_diagram_split.png
│   ├── 02_level_dan_return.png
│   ├── 03_ccf_prewhitened.png
│   ├── 03_respons_impuls_model.png
│   ├── 06_level_aktual_ramalan.png
│   ├── 06_galat_kumulatif.png
│   └── 06_boxplot_seed.png
├── requirements.txt                      # Core package versions matching the experimental environment
├── .gitignore                            # Excludes intermediate .npz training caches and temporary files
├── CITATION.cff                          # Machine-readable academic citation metadata
├── LICENSE                               # MIT License
└── README.md                             # Project documentation and ordered execution guide
```

> **Generated Artifacts on Execution:** Running the notebook locally populates `hasil_tf_lstm_2021/tabel/` (all CSV and LaTeX tables), `hasil_tf_lstm_2021/gambar/` (300 dpi PNG figures), `hasil_tf_lstm_2021/konfigurasi_terkunci.json` (locked hyperparameters), `hasil_tf_lstm_2021/ramalan_linear.csv`, `hasil_tf_lstm_2021/ramalan_uji.csv`, and an intermediate resumable cache in `hasil_tf_lstm_2021/antara/` (git-ignored).

---

## Dataset Description

Frozen raw closing-price CSV snapshots are included under [`hasil_tf_lstm_2021/data/`](hasil_tf_lstm_2021/data/README.md) so that running the notebook reproduces the exact numerical results reported in the paper without relying on live Yahoo Finance revisions.

| Series | Source & Ticker | Raw Observations | Date Coverage | Alignment Rule |
| :--- | :--- | :---: | :---: | :--- |
| **IHSG** | Yahoo Finance (`^JKSE`) | 1,403 | `2021-01-04` – `2026-10-30` | Exchange calendar reference |
| **USD/IDR** | Yahoo Finance (`IDR=X`) | 1,516 | `2021-01-01` – `2026-10-30` | Left-joined to IHSG; 1 missing day (`2025-04-21`) forward-filled |

After transforming prices into continuously compounded log returns ($y_t = \ln \text{IHSG}_t - \ln \text{IHSG}_{t-1}$, $x_t = \ln \text{USD/IDR}_t - \ln \text{USD/IDR}_{t-1}$) and dropping the initial boundary rows lacking $x_{t-1}$, the working sample consists of **1,401 daily return observations** (`2021-01-06` – `2026-10-30`), split chronologically into:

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

All modeling, verification tests, statistical evaluations, and robustness analyses are self-contained inside a single master notebook: **`TF_LSTM_IHSG_2021_hasil_penuh.ipynb`**. Execute it **strictly from top to bottom** (*Section 0 → Section 8*) from the repository root so that it automatically loads the frozen CSV snapshots in `hasil_tf_lstm_2021/data/`.

### Option A: Local Execution (Recommended for Exact Offline Reproduction)

```bash
jupyter notebook TF_LSTM_IHSG_2021_hasil_penuh.ipynb
```

Inside Jupyter, select **Kernel → Restart & Run All** to execute every section in order:

| Step | Notebook Section | Cells | Description | Key Outputs Generated | Approx. CPU Time |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **1** | **Section 0: Configuration** | 1–5 | Verifies packages, locks global settings (`FAST_MODE = False`, `RUN_ROBUSTNESS = True`), configures deterministic TensorFlow ops and plotting styles. | Directory scaffold under `hasil_tf_lstm_2021/` | < 0.1 min |
| **2** | **Section 1: Data Acquisition & Alignment** | 6–11 | Loads frozen `ihsg_mentah.csv` and `kurs_mentah.csv` (falls back to Yahoo Finance if absent), performs causal *left join* + forward-fill, diagnoses holiday gaps, extreme returns, and exchange-rate spikes. | `01_jumlah_baris.*`, `01_jeda_tanggal.*`, `01_return_ekstrem.*` | < 0.1 min |
| **3** | **Section 2: Chronological Split & EDA** | 12–14 | Partitions 1,401 returns into 70/10/20 train/val/test sets and computes descriptive statistics and series plots. | `02_split.*`, `02_deskriptif.*`, `02_diagram_split.png`, `02_level_dan_return.png` | < 0.1 min |
| **4** | **Section 3: Transfer Function Identification** | 15–33 | Runs ADF/KPSS, ACF/PACF, white-noise prewhitening of USD/IDR, prewhitened CCF, Granger causality, grid search over $(b,r,s)$ via AICc + adequacy diagnostics, parameter estimation, impulse response, and BDS/ARCH-LM residual tests (strictly on training data). | `03_stasioneritas.*`, `03_model_kurs.*`, `03_orde_tf.*`, `03_kecukupan_kandidat.*`, `03_arimax.*`, `03_diagnostik.*`, diagnostic PNGs | ~0.8 min |
| **5** | **Section 4: Rolling ARIMAX & ARIMA** | 34–37 | Generates expanding-window *ex-ante* and *ex-post* ARIMAX and ARIMA forecasts (refit every 20 days) and runs **Leakage Test 1**. | `ramalan_linear.csv` | ~0.4 min |
| **6** | **Section 5: LSTM, H1 & H2 Modeling** | 38–46 | Constructs masked lag windows, runs **Leakage Tests 2, 4, 6**, tunes LSTM/H1/H2 on validation set (3 seeds), locks best configs to JSON, runs **Tests 3, 5, 7**, and trains 10-seed rolling test forecasts (refit every 20 days). | `konfigurasi_terkunci.json`, `05_tuning_*.*`, `ramalan_uji.csv`, cache `.npz` in `antara/` | ~15.8 min |
| **7** | **Section 6: Out-of-Sample Evaluation** | 47–53 | Computes return/level metrics across 10 seeds, Holm-adjusted Diebold–Mariano (HLN) tests, nested Clark–West tests, *ex-ante* vs. *ex-post* diagnostics, and evaluation plots. | `06_metrik_uji.*`, `06_diebold_mariano.*`, `06_clark_west.*`, `06_*.png` | ~0.1 min |
| **8** | **Section 7: Robustness Checks** | 54–59 | Evaluates 5-day direct cumulative horizon ($h=5$) with multi-step verification test, outlier-excluded test set ($\lvert y_t \rvert \le 5\sigma_{\text{train}}$), and split-half subperiods. | `07_horizon5*.*`, `07_tanpa_outlier*.*`, `07_paruh1*.*`, `07_paruh2*.*`, `07_rekap.*` | ~7.5 min |
| **9** | **Section 8: Automated Paper Summary** | 60–63 | Compiles programmatic findings and limitations into Markdown, asserts all 8 verification checks passed, and optionally zips outputs in Colab. | `ringkasan.md` | < 0.1 min |

- **Total full-reproduction runtime (CPU):** ~24.5 minutes.
- **Quick smoke test (~1–2 minutes):** Set `FAST_MODE = True` in Section 0 (Cell 4). Outputs are isolated in `hasil_tf_lstm_2021/uji_cepat/` so they never overwrite full paper results.
- **Resumable execution:** Completed LSTM runs are cached by content hash in `hasil_tf_lstm_2021/antara/`; if a session is interrupted, re-running skips already completed models automatically.

### Option B: Google Colab

1. Click the **Open in Colab** badge at the top of this README, or clone the repository inside a Colab cell so the frozen CSVs are mounted locally:
   ```bash
   !git clone https://github.com/delfyan/tf-lstm-ihsg-usdidr.git
   %cd tf-lstm-ihsg-usdidr
   ```
2. *(Optional)* To preserve checkpoints across Colab timeouts, set `SIMPAN_KE_DRIVE = True` in Cell 4.
3. Click **Runtime → Run all** (CPU runtime is sufficient).

---

## Anti-Leakage Verification Suite

To guarantee strict *ex-ante* integrity, the notebook embeds **8 automated assertion tests** that must all pass before finalizing the summary:

| # | Automated Verification Check | Verified Property | Status |
| :---: | :--- | :--- | :---: |
| 1 | ARIMAX future-perturbation test | Perturbing $y_{t_0:}$ and $x_{t_0:}$ leaves *ex-ante* forecasts $\le t_0$ unchanged (max diff $< 10^{-17}$) | **PASSED** |
| 2 | LSTM input-window leakage test | Feature windows for target day $t$ strictly use indices $\le t-1$ and are invariant to future perturbation | **PASSED** |
| 3 | Test-date alignment test | All 6 models produce finite, aligned forecasts across all 281 unique out-of-sample test dates | **PASSED** |
| 4 | Feature/target scaler isolation test | `StandardScaler` statistics fit strictly on pre-origin training rows (invariant to post-origin corruption) | **PASSED** |
| 5 | Expanding-window refit schedule test | Training origins satisfy $t_{\text{last}} + h - 1 = o - 1$ for both $h=1$ and $h=5$ | **PASSED** |
| 6 | Positive-control learnability test | Compact LSTM architecture achieves RMSE ratio `0.534` ($< 0.90$) vs. mean baseline on synthetic nonlinear signal | **PASSED** |
| 7 | End-to-end neural forecast leakage test | Full ARIMAX → feature → LSTM pipeline forecast at $t_0$ has `0.0` difference under future perturbation | **PASSED** |
| 8 | Multi-step cumulative forecast verification | Vectorized dynamic $h$-step transfer-function formula matches `statsmodels.forecast()` to $< 10^{-18}$ | **PASSED** |

---

## Empirical Results

### 1. Transfer Function Identification (Training Set)

- **Exchange-Rate Prewhitening Model:** `AR([10, 11]), MA(2)` with constant — Ljung–Box p-values at lags 12, 20, and 24 are `0.351`, `0.385`, and `0.453` (passes white-noise adequacy).
- **Selected Transfer Function:** $(b, r, s) = (0, 0, 3)$ with `ARMA(0, 1)` noise (`AICc = -6725.980`; passes Ljung–Box lags 12 & 24 [`p = 0.073`, `0.299`] and residual-input CCF portmanteau lags 12 & 24 [`p = 0.096`, `0.340`]). Equivalent AICc candidates $(0, 1, 0)$ and $(0, 1, 1)$ failed lag-12 Ljung–Box adequacy.
- **Estimated Effects:** Contemporaneous impact $\hat{\omega}_0 = -0.1430$ ($p = 0.007$); long-run cumulative gain $= -0.3852$ (95% CI $[-0.6233,\; -0.1471]$). However, the joint likelihood-ratio test for lagged exchange-rate terms ($\text{lag} \ge 1$) is not statistically significant at 5% ($\text{LR} = 6.746$, $\text{df} = 3$, $p = 0.080$).
- **Residual Diagnostics:** Jarque–Bera ($p < 0.001$), BDS dimensions 2–5 (all $p < 0.001$), ARCH-LM lag 10 ($p < 0.001$), and Ljung–Box on squared residuals ($p < 0.001$) reject i.i.d. residuals, indicating strong conditional heteroskedasticity (volatility clustering) that may drive BDS rejections without necessarily implying exploitable conditional-mean predictability.

### 2. Main Out-of-Sample Forecast Evaluation ($h = 1$, 281 Test Days)

Neural model metrics are reported as mean $\pm$ standard deviation across 10 independent random seeds (locked validation configs: `units = 8`, `dropout = 0.2`, `epoch = 1`; `L = 5` for LSTM/H1 and `L = 4` for H2).

| Model | RMSE (Return) | MAE (Return) | Dir. Acc. (%) | RMSE (Level) | MAE (Level) | MAPE (%) | MASE | MASE / Naive | RMSE vs. RW (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random walk** | **0.017384** | **0.011422** | — | **116.09** | **79.08** | **1.15** | **1.9396** | **1.0000** | **0.00** |
| **ARIMA** | 0.017404 | 0.011443 | 51.96 | 116.19 | 79.23 | 1.15 | 1.9433 | 1.0019 | −0.11 |
| **H2** | 0.017454 ± 0.000079 | 0.011475 ± 0.000080 | 49.57 ± 2.56 | 116.55 ± 0.41 | 79.45 ± 0.49 | 1.15 ± 0.01 | 1.9486 ± 0.0119 | 1.0046 | −0.40 |
| **ARIMAX** | 0.017463 | 0.011506 | 49.47 | 116.55 | 79.67 | 1.16 | 1.9541 | 1.0074 | −0.45 |
| **LSTM** | 0.017490 ± 0.000152 | 0.011520 ± 0.000087 | 49.96 ± 2.06 | 116.75 ± 1.03 | 79.78 ± 0.57 | 1.16 ± 0.01 | 1.9566 ± 0.0141 | 1.0088 | −0.61 |
| **H1** | 0.017569 ± 0.000176 | 0.011592 ± 0.000099 | 47.65 ± 1.82 | 117.21 ± 1.23 | 80.27 ± 0.64 | 1.17 ± 0.01 | 1.9689 ± 0.0157 | 1.0151 | −1.07 |

- **Diebold–Mariano (HLN, Holm-adjusted $\alpha = 0.05$):** Across both squared and absolute loss, **no model significantly outperforms the naive random walk**, neither hybrid significantly outperforms its linear or neural components, and there is no statistically significant difference between **H1** and **H2** ($p_{\text{Holm}} = 0.196$ squared; $p_{\text{Holm}} = 0.120$ absolute).
- **Clark–West Nested Tests:** ARIMAX fails to improve upon Random Walk ($CW = -1.8841$, $p = 0.9702$) or nested ARIMA$(0,0,1)$ ($CW = -1.9351$, $p = 0.9735$).
- ***Ex-Post* Diagnostic:** Even when substituting realized same-day USD/IDR returns (*ex-post*), ARIMAX achieves return RMSE `0.017384` vs. `0.017463` *ex-ante* ($DM = -1.016$, $p = 0.311$).

<p align="center">
  <img src="assets/06_galat_kumulatif.png" alt="Cumulative Squared Forecast Error Difference vs Random Walk" width="800">
</p>
<p align="center">
  <img src="assets/06_boxplot_seed.png" alt="Out-of-Sample Return RMSE Distribution Across 10 Random Seeds" width="680">
</p>

### 3. Robustness Summary

| Experiment | Best RMSE Model | ARIMAX vs. RW (%) | LSTM vs. RW (%) | H1 vs. RW (%) | H2 vs. RW (%) | Significant Hybrid Wins (Holm 5%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Main Analysis ($h=1$, 281 days)** | Random walk | −0.45 | −0.61 | −1.07 | −0.40 | 0 / 16 |
| **Outlier-Excluded ($\lvert y_t \rvert \le 0.0392$, 270 days)** | Random walk | −0.57 | −0.92 | −1.48 | −0.63 | 0 / 16 |
| **Test Subperiod — First Half (140 days)** | ARIMA (+0.16%) | −0.08 | −0.47 | −0.56 | −0.29 | 0 / 16 |
| **Test Subperiod — Second Half (141 days)** | Random walk | −0.62 | −0.67 | −1.29 | −0.46 | 0 / 16 *(RW beats ARIMAX & H1; LSTM beats H1)* |
| **Five-Day Direct Horizon ($h=5$, 277 origins)** | Random walk | −0.09 | −0.77 | −1.42 | −0.49 | 0 / 16 |

---

## Methodological Disclosure & Limitations

1. **Bidirectional Feedback:** Granger causality ($p < 0.001$) and prewhitened CCF negative lags (`[-19, -11, -4, -2, -1]`) indicate feedback from IHSG returns to subsequent USD/IDR returns. The unidirectional transfer-function assumption is therefore not strictly satisfied, and parameter estimates must be interpreted as predictive rather than structural causal effects.
2. **Data-Driven Prewhitening Lags:** The exchange-rate model (`AR([10, 11]), MA(2)`) satisfies Ljung–Box diagnostics, but its sparse AR lags were selected empirically from residual autocorrelations, rendering post-selection p-values optimistic.
3. **Yahoo Finance Exchange-Rate Data Artifacts:** Yahoo Finance FX daily bar timestamps can shift relative to Indonesia Stock Exchange closing hours and contain isolated single-day spikes (e.g., `2025-06-12` recorded at `15,778` vs. Bank Indonesia JISDOR `16,237`), which are intentionally left uncorrected to preserve strict *ex-ante* validity.
4. **Iterative Specification Refinement:** Because an earlier prototype and exploratory rapid-mode checks (LightGBM, NBEATSx, alternative date spans, and Bank Indonesia JISDOR) were examined prior to locking this final protocol, the out-of-sample test period is not strictly untouched; nevertheless, all formal hypothesis tests consistently yield null results against the random walk.

---

## Citation

If you use this code, dataset snapshot, or methodological framework in your research, please cite it using GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or the BibTeX entry below:

```bibtex
@misc{akbar2026tflstmihsg,
  author       = {Akbar, Muhammad Karunia and Imanulloh, Ilham Ramadhani and Anggoro, Delfyan Ageng and Adhelia, Zalfa and Rahman, Fadhil and Hanif, Cikal Abyakta and Kurniawan, Irfan},
  title        = {Hybrid Transfer Function--LSTM Models for IHSG Return Forecasting with USD/IDR Exogenous Input},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/delfyan/tf-lstm-ihsg-usdidr}}
}
```

---

## License

This project is released under the **[MIT License](LICENSE)**.
