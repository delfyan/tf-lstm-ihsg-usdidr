# Empirical Results Summary

**Sample:** 1,401 daily log-return observations (`2021-01-06` to `2026-10-30`), split chronologically into 980 training days (`2021-01-06`–`2025-01-20`), 140 validation days (`2025-01-21`–`2025-09-01`), and 281 out-of-sample test days (`2025-09-02`–`2026-10-30`).

---

## 1. Transfer-Function Lag Structure $(b, r, s)$

- **Selected Specification:** $(b, r, s) = (0, 0, 3)$ with `ARMA(0, 1)` noise (`AICc = -6725.980`). While $(0, 1, 0)$ achieved a slightly lower raw AICc ($\Delta\text{AICc} = 1.85$), $(0, 0, 3)$ was the lowest-AICc equivalent candidate to pass all joint adequacy diagnostics (Ljung–Box lags 12 & 24: $p = 0.073$, $p = 0.299$; residual-input CCF portmanteau lags 12 & 24: $p = 0.096$, $p = 0.340$).
- **Economic & Predictive Magnitude:** The contemporaneous exchange-rate coefficient is $\hat{\omega}_0 = -0.1430$ ($p = 0.007$), and the cumulative long-run gain is $-0.3852$ (95% CI $[-0.6233,\; -0.1471]$), implying that a 1% USD/IDR depreciation is associated with an approximate $-0.39\%$ IHSG return adjustment. However, the joint likelihood-ratio test for lagged exchange-rate terms ($\text{lag} \ge 1$)—the only component directly usable for *ex-ante* forecasting—is not statistically significant at the 5% level ($\text{LR} = 6.746$, $\text{df} = 3$, $p = 0.080$).

## 2. Residual Nonlinearity Diagnostics

- Both the BDS test (dimensions 2–5, all $p < 0.001$; dimension 2: $p = 0.0001$) and conditional volatility tests (ARCH-LM lag 10: $p < 0.001$; Ljung–Box on squared residuals lags 12 & 24: $p < 0.001$) strongly reject i.i.d. residuals.
- Because the BDS test cannot distinguish conditional-mean nonlinearity from conditional-variance clustering (ARCH effects), the significant BDS statistics may largely reflect volatility clustering rather than exploitable mean predictability.

## 3. Out-of-Sample Accuracy vs. Naive and Component Benchmarks ($h = 1$)

- **Versus Naive Random Walk:** **No statistical evidence** shows that either hybrid (H1 or H2) outperforms the naive random walk.
- **Versus Component Models:** **No statistical evidence** shows that either hybrid outperforms standalone ARIMA, ARIMAX, or LSTM.
- **Descriptive Return RMSE Ordering (lowest to highest):** Random walk (`0.017384`), ARIMA (`0.017404`), H2 (`0.017454`), ARIMAX (`0.017463`), LSTM (`0.017490`), H1 (`0.017569`).
- **Validation Early Stopping:** Early stopping terminated immediately at `epoch = 1` across LSTM, H1, and H2, confirming that additional neural training degraded out-of-sample validation RMSE rather than extracting persistent conditional-mean patterns.
- **Holm-Adjusted Diebold–Mariano (HLN) Pairwise Results ($\alpha = 0.05$):**
  - H1 vs. Random walk: no significant difference (squared $p_{\text{Holm}} = 0.084$; absolute $p_{\text{Holm}} = 0.059$).
  - H1 vs. ARIMA: no significant difference (squared $p_{\text{Holm}} = 0.091$; absolute $p_{\text{Holm}} = 0.085$).
  - H1 vs. ARIMAX: no significant difference (squared $p_{\text{Holm}} = 0.628$; absolute $p_{\text{Holm}} = 0.897$).
  - H1 vs. LSTM: no significant difference (squared $p_{\text{Holm}} = 0.153$; absolute $p_{\text{Holm}} = 0.168$).
  - H2 vs. Random walk: no significant difference (squared $p_{\text{Holm}} = 0.358$; absolute $p_{\text{Holm}} = 0.462$).
  - H2 vs. ARIMA: no significant difference (squared $p_{\text{Holm}} = 1.000$; absolute $p_{\text{Holm}} = 0.961$).
  - H2 vs. ARIMAX: no significant difference (squared $p_{\text{Holm}} = 0.628$; absolute $p_{\text{Holm}} = 0.507$).
  - H2 vs. LSTM: no significant difference (squared $p_{\text{Holm}} = 1.000$; absolute $p_{\text{Holm}} = 0.897$).

## 4. Hybrid Comparison (H1 vs. H2)

- **No statistically significant accuracy difference** is observed between H1 and H2 (squared loss $p_{\text{Holm}} = 0.196$; absolute loss $p_{\text{Holm}} = 0.120$), although H2 attains a lower seed-averaged return RMSE (`0.017454` vs. `0.017569`).

## 5. Robustness Checks (Holm-Adjusted $\alpha = 0.05$)

- **Outlier-Excluded ($|y_t| \le 0.0392$, 270 days):** Lowest RMSE = Random walk; no significant pairwise differences.
- **First Half of Test Set (140 days):** Lowest RMSE = ARIMA; no significant pairwise differences.
- **Second Half of Test Set (141 days):** Lowest RMSE = Random walk; Random walk significantly outperforms ARIMAX (squared $p_{\text{Holm}} = 0.046$; absolute $p_{\text{Holm}} = 0.018$) and H1 (squared $p_{\text{Holm}} = 0.046$; absolute $p_{\text{Holm}} = 0.010$), and standalone LSTM significantly outperforms H1 (absolute $p_{\text{Holm}} = 0.022$).
- **Five-Day Direct Horizon ($h = 5$, 277 origins):** Lowest RMSE = Random walk (`0.041680`); no significant pairwise differences.

## 6. Key Limitations

- Bidirectional Granger causality ($p < 0.001$; negative CCF lags `[-19, -11, -4, -2, -1]`) violates the strict unidirectional transfer-function assumption; estimated coefficients are predictive rather than causal.
- The sparse AR lags (`[10, 11]`) in the USD/IDR prewhitening model were selected empirically from residual autocorrelations, making post-selection p-values optimistic.
- Yahoo Finance FX date timestamps may exhibit slight timezone misalignment with Jakarta Stock Exchange closing times and contain isolated quote anomalies (e.g., `2025-06-12`: `15,778` vs. Bank Indonesia JISDOR `16,237`).
- One IHSG trading day (`2025-04-21`) lacked a contemporaneous Yahoo Finance USD/IDR quote and was forward-filled.
- The final experimental protocol reflects methodological refinements conducted after evaluating an initial prototype on the same test window, alongside preliminary rapid-mode checks of alternative models, sample spans, and JISDOR data.
