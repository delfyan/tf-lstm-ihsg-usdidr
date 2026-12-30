# Dataset Documentation

This directory stores the frozen raw daily closing-price snapshots used to reproduce all empirical results reported in the study. Archiving these snapshots in the repository ensures bit-for-bit reproducibility even if upstream financial data providers retroactively adjust historical records.

## Files

| File | Description | Source Ticker | Observations | Date Range | Columns |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `ihsg_raw.csv` | Daily closing level of the Jakarta Composite Index (IHSG) | Yahoo Finance (`^JKSE`) | 1,403 | `2021-01-04` to `2026-10-30` | `Date`, `IHSG` |
| `usd_idr_raw.csv` | Daily closing USD/IDR exchange rate | Yahoo Finance (`IDR=X`) | 1,516 | `2021-01-01` to `2026-10-30` | `Date`, `USD_IDR` |

## Preprocessing & Calendar Alignment

1. **Calendar Reference:** The IHSG trading calendar (`1,403` days) serves as the primary index.
2. **Causal Alignment:** USD/IDR closing rates are merged via a *left join* onto IHSG trading dates. Exactly **1 trading day** (`2025-04-21`) lacked a corresponding USD/IDR quote and is forward-filled (`ffill`) using the last prior available exchange rate. Linear interpolation is intentionally excluded to prevent look-ahead leakage.
3. **Return Transformation:** Continuously compounded daily log returns are computed as $`y_t = \ln(\text{IHSG}_t / \text{IHSG}_{t-1})`$ and $`x_t = \ln(\text{USD/IDR}_t / \text{USD/IDR}_{t-1})`$. Dropping the initial boundary rows without $`x_{t-1}`$ yields **1,401 modeling observations** (`2021-01-06` to `2026-10-30`).
4. **Data Quality Note:** Six single-day exchange-rate reversals exceeding $`\pm 2\%`$ exist in the Yahoo Finance `IDR=X` feed (`2025-06-12`, `2025-06-17`, `2025-06-18`, `2025-06-19`, `2025-10-28`, and `2025-10-31`). These are retained unmodified by default (`CORRECT_FX_SPIKES = False`) because identifying a reversal on day $`t`$ requires observing day $`t+1`$, which would violate *ex-ante* forecasting integrity.

## Automatic Loading

When `TF_LSTM_IHSG_USDIDR.ipynb` is executed from the repository root, Section 1 (`load_data()`) automatically detects `results_tf_lstm/data/ihsg_raw.csv` and `results_tf_lstm/data/usd_idr_raw.csv` and loads them directly (`Data source: saved CSV (Yahoo Finance)`) without querying Yahoo Finance.
