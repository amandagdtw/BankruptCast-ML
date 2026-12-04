# BankruptCast-ML

**Predicting corporate bankruptcy from public financial, market, and macroeconomic data**

**STAT/DSAI 6060 — Python for Data Science**  
Utah State University | Fall 2026

**Authors:** Shalu Shalu and Amanda Gamlath

---

## Overview
Corporate bankruptcy prediction plays an important role in financial risk assessment and early identification of financially distressed companies.
This project predicts whether a U.S. public company will file for bankruptcy within roughly one
year, using only **free, public data**. It covers the full data-science pipeline in Python:

1. **Data collection**: SEC EDGAR APIs, Yahoo Finance and FRED (`collect_data.py`)
2. **Data wrangling**: building a clean firm-year panel (`02_wrangling.ipynb`)
3. **Exploratory analysis**: distributions, correlations, PCA and PHATE (`03_eda.ipynb`)
4. **Modeling**: logistic regression, random forest and gradient boosting against the Altman
   Z-score benchmark (`04_modeling.ipynb`)

**Research question:** how much predictive power do accounting ratios, market value and
macroeconomic conditions each contribute, and which signals matter most?

## Key results

The panel has 67,397 firm-years from 9,557 firms (fiscal years 2010–2024), with 592 bankruptcies
(0.88%). Models are trained on 2010–2019 and tested on 2020–2024, which they never saw during
training. The test years contain 194 bankruptcies, a 0.84% base rate.

| Model (test years 2020–2024) | ROC-AUC | PR-AUC | Bankruptcies in top 10% of risk |
|---|---|---|---|
| Altman Z-score (benchmark) | 0.756 | 0.028 | 40% |
| Logistic regression | 0.890 | 0.074 | 68% |
| Random forest | 0.865 | 0.107 | 58% |
| **Gradient boosting** | **0.894** | **0.130** | **68%** |

*Models use accounting ratios, public float and macro features (feature set 3).*

- Every model beats the Altman Z-score in every test year. A firm-level bootstrap shows that
  gradient boosting catches **28 percentage points more** of the bankruptcies in its top 10% than
  the Z-score does (95% CI: 19–37 points).
- **Accounting ratios** carry most of the signal, and **market value** (the SEC-reported public
  float) adds a statistically significant improvement. **Macroeconomic variables add no measurable
  value.**
- The most important features are firm size, market value relative to liabilities, profitability
  (EBIT/assets, net income/assets), leverage and working capital.
- The models rank firms reliably, but their probability estimates need recalibration when the
  overall bankruptcy rate changes over time.

Full details are in the final report.

## Repository structure

```
BankruptCast-ML/
├── README.md
├── requirements.txt         # Python packages
├── collect_data.py          # Step 1: downloads all raw data from public APIs
├── 02_wrangling.ipynb       # Step 2: cleans and builds the firm-year panel
├── 03_eda.ipynb             # Step 3: exploratory data analysis
├── 04_modeling.ipynb        # Step 4: models, evaluation, interpretation
├── data/
│   ├── README.md            # how to rebuild the data (data files are not stored here)
│   ├── sample_selection.csv # observations remaining after each cleaning step
│   └── data_dictionary.csv  # variables in the final panel
├── figures/                 # all figures produced by the notebooks
└── results/                 # model results (CSV): test metrics, bootstrap, importance
```

## Data sources

| Source | What we use | Access |
|---|---|---|
| [SEC EDGAR XBRL frames API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | 24 financial statement items and public float for all SEC filers | free, no key |
| [SEC EDGAR full-text search](https://www.sec.gov/edgar/search/) | 8-K filings reporting Item 1.03 "Bankruptcy or Receivership" (the labels) | free, no key |
| SEC EDGAR submissions API | Industry (SIC) codes and tickers | free, no key |
| [Yahoo Finance](https://finance.yahoo.com/) via [yfinance](https://github.com/ranaroussi/yfinance) | Daily stock prices and volume | free, no key |
| [FRED](https://fred.stlouisfed.org/) | 13 macro series: credit spreads, yield curve, unemployment, VIX, and more | free, no key |

The data files are **not included** because they are large (several hundred MB), but they can be
rebuilt exactly with the steps below.

## How to reproduce

**1. Install packages** (Python 3.10 or newer):

```bash
pip install -r requirements.txt
# or, with uv:
uv pip install -r requirements.txt
```

**2. Download the raw data.** This takes about 1–2 hours, mostly waiting on the SEC's rate limit.
The SEC requires a User-Agent with your name and e-mail:

```bash
python collect_data.py all --user-agent "Your Name your.email@example.com"
```

This creates `data/raw/`. Every response is cached, so if the download is interrupted, run the
same command again and it resumes where it stopped. To try it on a small sample first:

```bash
python collect_data.py sec-frames --user-agent "..."
python collect_data.py labels     --user-agent "..."
python collect_data.py firms      --user-agent "..." --max-firms 100
python collect_data.py prices     --user-agent "..." --max-firms 100
python collect_data.py fred
```

**3. Run the notebooks in order:**

| Notebook | Output | Run time |
|---|---|---|
| `02_wrangling.ipynb` | `data/processed/panel.parquet`, `sample_selection.csv`, `data_dictionary.csv` | ~2–5 min |
| `03_eda.ipynb` | figures in `figures/` | ~2–5 min |
| `04_modeling.ipynb` | result tables in `results/`, figures in `figures/` | ~10–20 min |

The notebooks work whether they sit in the project root or in a `notebooks/` subfolder.

## Methods in brief

- **Unit of analysis:** a firm-year, meaning one company's annual financial statements.
- **Label:** `y = 1` if the firm files an 8-K reporting bankruptcy (Item 1.03) within 12 months
  after its annual report becomes public. The report is assumed public 90 days after fiscal-year
  end, so the window is up to 455 days for a firm's last report.
- **Features:**
  - 17 financial ratios from Altman (1968) and Ohlson (1980), covering leverage, profitability,
    liquidity, cash flow, size and public float;
  - 13 macroeconomic features;
  - 4 stock-market features, used only for the subsample of firms with price data.
- **Out-of-time validation:** train on 2010–2017, tune hyperparameters on 2018–2019, and test once
  on 2020–2024.
- **Class imbalance:** class-weighted models, evaluated with PR-AUC and top-decile capture rather
  than accuracy.
- **Uncertainty:** a firm-level (cluster) bootstrap with 1,000 resamples.
- **Interpretation:** logistic-regression coefficients, permutation importance and SHAP values.

## Limitations

- Labels capture **formal bankruptcy filings** only. Firms that delist or dissolve without filing
  are not counted.
- The actual 10-K filing date is not available in the SEC frames data, so a 90-day lag is assumed.
- XBRL data start in 2009–2011, so the sample covers about one credit cycle.
- Yahoo Finance lacks most delisted stocks: only 64 of the 592 bankruptcies have price data. Stock
  features could therefore be tested only on a small subsample.

## Future Work

Potential directions for extending this project include:

- **Rolling-window validation:** Evaluate model performance across multiple time periods to assess temporal stability.
- **Time-varying probability calibration:** Adjust predicted probabilities to account for changes in bankruptcy rates over time.
- **Textual features from SEC filings:** Incorporate information from risk disclosures and auditor reports to capture additional signals of financial distress.
- **Broader definitions of corporate distress:** Extend the outcome beyond formal bankruptcy filings to include financial distress and performance-related delistings.
  
## Main Packages

pandas, NumPy, requests, yfinance, scikit-learn, SciPy, Matplotlib, PHATE, SHAP, and PyArrow.

See [requirements.txt](requirements.txt) for the complete list of dependencies.

## References

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate
  bankruptcy. *Journal of Finance*, 23(4), 589–609.
- Ohlson, J. A. (1980). Financial ratios and the probabilistic prediction of bankruptcy.
  *Journal of Accounting Research*, 18(1), 109–131.
- Shumway, T. (2001). Forecasting bankruptcy more accurately: A simple hazard model.
  *Journal of Business*, 74(1), 101–124.
- Moon, K. R., et al. (2019). Visualizing structure and transitions in high-dimensional
  biological data. *Nature Biotechnology*, 37, 1482–1492.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions.
  *NeurIPS*, 30.
