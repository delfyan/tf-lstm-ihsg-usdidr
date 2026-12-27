# Summary of results

Data: 1401 daily returns, 2021-01-06 to 2026-10-30. Test data: 281 days from 2025-09-02.

**1. What is the (b, r, s) structure of the effect of USD/IDR on IHSG returns?**
Order used: (b, r, s) = (0, 0, 3), with ARMA(0,1) noise. The candidate with the smallest AICc is (0, 1, 0). Order (0, 0, 3) was selected because it has the smallest AICc among the equivalent candidates that pass every adequacy test (AICc difference: 1.85). The exchange rate has a same-day effect, ω₀ = -0.1430 (p = 0.007, significant). The cumulative long-run effect is -0.3852 (95% confidence interval: -0.6233 to -0.1471): a 1% increase in USD/IDR is associated with a change of about -0.39% in the IHSG. The effect of previous days' exchange rates, the only part directly useful for forecasting, is not significant in the training data (likelihood ratio test, p = 0.080). Other candidates that are equivalent by AICc: [(0, 1, 0), (0, 1, 1)], so this order is not definitive. P-values were computed after order selection and therefore tend to be optimistic. All autocorrelation and transfer function adequacy tests pass at the 5% level. 

**2. Do the ARIMAX residuals still contain nonlinear patterns?**
BDS rejects i.i.d. residuals, and the volatility tests (ARCH-LM or Ljung-Box on squared residuals) are significant as well. The residuals still contain dependence, but BDS cannot separate nonlinear patterns in the mean from volatility clustering. Because ARCH effects are detected, the BDS rejection may come entirely from volatility, which does not necessarily help forecast the mean return. (BDS dimension 2: p < 0.001; ARCH-LM: p < 0.001.)

**3. Do the hybrids beat the naive forecast, the transfer function alone, and the LSTM alone?**
*Against naive.* **There is no evidence that the hybrids are more accurate than the naive forecast.** *Against their components.* **There is no evidence that the hybrids are more accurate than ARIMA, ARIMAX, or the standalone LSTM.** Return RMSE from smallest to largest: Random walk (0.017384), ARIMA (0.017404), H2 (0.017454), ARIMAX (0.017463), LSTM (0.017490), H1 (0.017569). This ranking is descriptive and must be read together with the tests below. All differences that are significant after Holm, including those between benchmark models: none. *Early stopping* ended training almost immediately for LSTM (epochs: 1), H1 (epochs: 1), H2 (epochs: 1): longer training made the validation RMSE worse. This indicates that the LSTM found no pattern in the mean return that holds outside the training data. On the validation data, the best configuration does not beat the naive forecast for: H1, H2. 

- H1 vs Random walk: no evidence of a difference in accuracy (squared loss, p = 0.084 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.059 after Holm).
- H1 vs ARIMA: no evidence of a difference in accuracy (squared loss, p = 0.091 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.085 after Holm).
- H1 vs ARIMAX: no evidence of a difference in accuracy (squared loss, p = 0.628 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.897 after Holm).
- H1 vs LSTM: no evidence of a difference in accuracy (squared loss, p = 0.153 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.168 after Holm).
- H2 vs Random walk: no evidence of a difference in accuracy (squared loss, p = 0.358 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.462 after Holm).
- H2 vs ARIMA: no evidence of a difference in accuracy (squared loss, p = 1.000 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.961 after Holm).
- H2 vs ARIMAX: no evidence of a difference in accuracy (squared loss, p = 0.628 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.507 after Holm).
- H2 vs LSTM: no evidence of a difference in accuracy (squared loss, p = 1.000 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.897 after Holm).

**4. Which hybrid form is more accurate?**
**There is no evidence of a difference in accuracy between H1 and H2.** H1 vs H2: no evidence of a difference in accuracy (squared loss, p = 0.196 after Holm); no evidence of a difference in accuracy (absolute loss, p = 0.120 after Holm). Mean RMSE across seeds: H1 0.017569, H2 0.017454.

**Robustness** (differences that are significant after Holm)

- Without outliers: smallest RMSE Random walk; significant differences: none.
- First half of the test data: smallest RMSE ARIMA; significant differences: none.
- Second half of the test data: smallest RMSE Random walk; significant differences: Random walk more accurate than ARIMAX (squared loss, p = 0.046); Random walk more accurate than H1 (squared loss, p = 0.046); Random walk more accurate than ARIMAX (absolute loss, p = 0.018); Random walk more accurate than H1 (absolute loss, p = 0.010); LSTM more accurate than H1 (absolute loss, p = 0.022).
- 5-day horizon: smallest RMSE Random walk; significant differences: none.

**Limitations**

- There is feedback from the IHSG to the exchange rate (Granger, p < 0.001; significant negative lags: [-19, -11, -4, -2, -1]), so the one-way assumption of the transfer function is not fully met. The coefficients describe predictive, not causal, relationships.
- The exchange rate model (AR lags [10, 11], MA lags [1, 2], with a constant) passes the Ljung-Box test, but its AR lags were chosen from residual patterns in the training data, not from theory, so its p-values tend to be optimistic.
- Yahoo Finance's exchange rate dates may be off by about one day from the true dates, which can shift the lags and the strength of the measured exchange rate-IHSG relationship.
- The exchange rate was missing on 1 trading day(s) and was filled with the previous value.
- Yahoo Finance's exchange rate contains several spikes that are most likely recording errors. For example, on 12 June 2025 Yahoo recorded 15,778, whereas Bank Indonesia's JISDOR was 16,237. The data were not corrected, so the measured exchange rate-IHSG relationship may be weaker than the true one.
- The design was revised after the results of the first version on the same test data had been seen, and several other sample periods and another exchange rate source were tried.
