# BNPL Trend Forecasting: SARIMA vs LSTM

Time series analysis and forecasting of weekly Google Search interest for **"Buy Now Pay Later"** in the United States (2004–2026), using classical statistical and deep learning methods.

---

## Overview

Buy Now Pay Later (BNPL) has emerged as one of the fastest-growing segments in consumer fintech. This project applies the full **Box-Jenkins methodology** to model and forecast BNPL search interest, and compares the result against an LSTM-based deep learning approach.

---

## Data

- **Source**: [Google Trends](https://trends.google.com), retrieved via the `gtrendsR` package in R
- **Keyword**: "buy now pay later" (United States)
- **Frequency**: Weekly
- **Period**: January 2004 – June 2026
- **Sample size**: 1,174 observations (1,164 training / 10 testing)
- **Scale**: Relative search interest, 0–100

---

## Methods

### SARIMA (Box-Jenkins)
- Log transformation (`log1p`) for variance stabilization
- Stationarity confirmed via ADF test (p = 0.01)
- Model identification via ACF, PACF, and EACF
- Candidate models compared by BIC
- **Final model**: SARIMA(2,0,1)(1,0,1)[52]

### LSTM (Deep Learning)
- Look-back window: 52 weeks
- Architecture: LSTM(64) → Dense(32) → Dense(1)
- Training: 50 epochs, batch size 32, Adam optimizer
- Forecasting: Recursive rolling prediction (fair comparison with SARIMA)

---

## Results

| Model | RMSE (log scale) |
|-------|-----------------|
| SARIMA(2,0,1)(1,0,1)[52] | **0.1023** |
| LSTM (rolling) | 1.6124 |

SARIMA outperforms LSTM by approximately **15.8×** on this dataset. The series is dominated by strong linear AR dependence and annual seasonality — structures that SARIMA captures parametrically and efficiently, leaving little nonlinear pattern for LSTM to exploit.

---

## Residual Diagnostics

The Ljung-Box test (Q* = 356.45, df = 99, p < 2.2e-16) rejects white noise residuals, indicating the model does not fully capture all dependence structure. Additional concerns include heteroscedastic behavior in the early period (pre-2008) and leptokurtic residuals. These limitations are acknowledged and discussed in the full report.

---

## Repository Structure

```
bnpl-trend-forecasting/
├── data/
│   └── bnpl_weekly.csv         # Weekly Google Trends data
├── R/
│   └── final_project.Rmd       # Full analysis (Box-Jenkins pipeline)
├── python/
│   └── lstm_forecast.py        # LSTM model and rolling forecast
├── output/
│   ├── final_project.pdf       # Knitted report
│   ├── output5.png             # LSTM fitted values plot
│   └── output6.png             # LSTM zoomed forecast plot
└── README.md
```

---

## How to Run

**R (SARIMA)**
```r
# Install dependencies
install.packages(c("TSA", "forecast", "tseries", "ggplot2", "dplyr", "gtrendsR"))

# Open and knit
rmarkdown::render("R/final_project.Rmd")
```

**Python (LSTM)**
```bash
pip install numpy pandas tensorflow scikit-learn matplotlib
python python/lstm_forecast.py
```

---

## Tech Stack

| Language | Libraries |
|----------|-----------|
| R | `forecast`, `TSA`, `tseries`, `ggplot2`, `gtrendsR` |
| Python | `TensorFlow/Keras`, `NumPy`, `pandas`, `scikit-learn` |

---

## Key Takeaways

- For short univariate series with strong seasonality, classical SARIMA remains highly competitive against deep learning
- Fair model comparison requires identical information sets — LSTM must use recursive (rolling) prediction, not true test values as inputs
- Residual diagnostics are essential: a visually acceptable ACF can mask significant dependence detected by formal tests (Ljung-Box) at large n
