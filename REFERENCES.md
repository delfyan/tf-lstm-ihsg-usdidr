# References

Methodological and empirical literature underlying the models, diagnostics, and forecast-evaluation procedures implemented in `TF_LSTM_IHSG_USDIDR.ipynb`.

## Time Series Econometrics & Transfer Function Modeling

- **Box, G. E. P., Jenkins, G. M., Reinsel, G. C., & Ljung, G. M. (2015).** *Time Series Analysis: Forecasting and Control* (5th ed.). John Wiley & Sons.  
  *(Box–Jenkins transfer function identification, prewhitening, cross-correlation impulse response weights, and residual–input portmanteau adequacy tests.)*
- **Dickey, D. A., & Fuller, W. A. (1979).** Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, 74(366a), 427–431.  
  *(Augmented Dickey–Fuller unit-root test.)*
- **Granger, C. W. J. (1969).** Investigating causal relations by econometric models and cross-spectral methods. *Econometrica*, 37(3), 424–438.  
  *(Bidirectional Granger causality testing.)*
- **Hurvich, C. M., & Tsai, C.-L. (1989).** Regression and time series model selection in small samples. *Biometrika*, 76(2), 297–307.  
  *(Bias-corrected Akaike Information Criterion, AICc.)*
- **Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., & Shin, Y. (1992).** Testing the null hypothesis of stationarity against the alternative of a unit root. *Journal of Econometrics*, 54(1–3), 159–178.  
  *(KPSS stationarity test.)*
- **Ljung, G. M., & Box, G. E. P. (1978).** On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303.  
  *(Ljung–Box portmanteau autocorrelation test on residuals and squared residuals.)*

## Nonlinearity & Conditional Heteroskedasticity Diagnostics

- **Broock, W. A., Scheinkman, J. A., Dechert, W. D., & LeBaron, B. (1996).** A test for independence based on the correlation dimension. *Econometric Reviews*, 15(3), 197–235.  
  *(BDS test for residual i.i.d. independence and nonlinear dependence.)*
- **Engle, R. F. (1982).** Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.  
  *(ARCH-LM test for conditional volatility clustering.)*
- **Jarque, C. M., & Bera, A. K. (1980).** Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters*, 6(3), 255–259.  
  *(Jarque–Bera normality test.)*

## Deep Learning & Hybrid Linear–Nonlinear Forecasting

- **Hochreiter, S., & Schmidhuber, J. (1997).** Long short-term memory. *Neural Computation*, 9(8), 1735–1780.  
  *(LSTM recurrent neural network architecture.)*
- **Zhang, G. P. (2003).** Time series forecasting using a hybrid ARIMA and neural network model. *Neurocomputing*, 50, 159–175.  
  *(Additive residual-modeling hybrid paradigm corresponding to H1.)*
- **Khashei, M., & Bijari, M. (2011).** A novel hybridization of artificial neural networks and ARIMA models for time series forecasting. *Applied Soft Computing*, 11(2), 2664–2675.  
  *(Alternative linear–nonlinear hybrid integration using linear-model structure to inform neural inputs, related to H2.)*

## Forecast Evaluation, Benchmarks & Multiple Testing

- **Clark, T. E., & West, K. D. (2007).** Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291–311.  
  *(One-sided Clark–West test for nested linear models: Random walk vs. ARIMAX and ARIMA vs. ARIMAX.)*
- **Diebold, F. X., & Mariano, R. S. (1995).** Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.  
  *(Diebold–Mariano equal predictive accuracy test.)*
- **Fama, E. F. (1970).** Efficient capital markets: A review of theory and empirical work. *The Journal of Finance*, 25(2), 383–417.  
  *(Random-walk benchmark in daily equity return forecasting.)*
- **Harvey, D., Leybourne, S., & Newbold, P. (1997).** Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.  
  *(Harvey–Leybourne–Newbold finite-sample correction for the Diebold–Mariano statistic.)*
- **Holm, S. (1979).** A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.  
  *(Holm–Bonferroni family-wise error rate adjustment across pairwise comparisons.)*
- **Hyndman, R. J., & Koehler, A. B. (2006).** Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688.  
  *(Mean Absolute Scaled Error, MASE, and scale-free forecast evaluation.)*
- **Meese, R. A., & Rogoff, K. (1983).** Empirical exchange rate models of the seventies: Do they fit out of sample? *Journal of International Economics*, 14(1–2), 3–24.  
  *(Difficulty of outperforming the naive random walk in out-of-sample exchange-rate and financial forecasting.)*
