
# Predicting Corporate Bankruptcy

*An early-warning approach using public financial, market, and macroeconomic data*

**STAT/DSAI 6060 | Utah State University | Fall 2026**

**Authors:** Shalu Shalu and Thamali Amanda Gamlath Dissanayakalage

## Project Overview

Can publicly available financial data help identify companies at risk of bankruptcy before they fail?

This project develops machine learning models to predict corporate bankruptcy among U.S. public companies within approximately one year. Using financial statements, market information, and macroeconomic indicators, we investigate the predictive contribution of different types of information and compare machine learning models with the traditional Altman Z-score.

| Study Period | Companies | Firm-years | Bankruptcy Events |
| :---: | ---: | ---: | ---: |
| 2010–2024 | 9,557 | 67,397 | 592 (0.88%) |

## Data Sources

All data were collected from publicly available sources.

| Source | Description |
| --- | --- |
| [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | Financial statements, company information, public float, and bankruptcy filings |
| [Yahoo Finance](https://finance.yahoo.com/) | Historical stock prices and trading volume |
| [FRED](https://fred.stlouisfed.org/) | 13 macroeconomic indicators, including interest rates, credit spreads, and unemployment |

The processed dataset contains one observation per company and fiscal year, with financial ratios, market features, macroeconomic indicators, and a binary bankruptcy outcome.

## Repository Structure

```text
.
├── notebooks/
│   ├── 01_collect_data.py
│   ├── 02_wrangling.ipynb
│   ├── 03_eda.ipynb
│   └── 04_modeling.ipynb
│
├── data/
│   ├── raw/
│   └── processed/
│
├── figures/
├── results/
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

| Directory | Contents |
| --- | --- |
| `notebooks/` | Data collection and analysis code |
| `data/raw/` | Original data collected from public sources |
| `data/processed/` | Cleaned, analysis-ready datasets |
| `figures/` | Exploratory and model evaluation visualizations |
| `results/` | Numerical results and model performance summaries |
| `reports/` | Project proposal, progress report, and final report |

## Analysis Workflow

### 01. Data Collection

[01_collect_data.py](notebooks/01_collect_data.py)

- Retrieve financial statements and bankruptcy filings from SEC EDGAR.
- Collect company information and historical stock prices.
- Download macroeconomic time series from FRED.

### 02. Data Wrangling and Feature Engineering

[02_wrangling.ipynb](notebooks/02_wrangling.ipynb)

- Clean, reshape, and integrate data from multiple sources.
- Align financial statements with fiscal-year dates.
- Construct bankruptcy labels and apply sample restrictions.
- Engineer financial ratios, market features, and macroeconomic indicators.
- Generate the analysis-ready firm-year panel.

### 03. Exploratory Data Analysis

[03_eda.ipynb](notebooks/03_eda.ipynb)

- Examine bankruptcy patterns across years and industries.
- Compare financial characteristics of bankrupt and non-bankrupt firms.
- Investigate missing values, correlations, and nonlinear relationships.
- Explore the structure of the data using PCA and PHATE.

### 04. Predictive Modeling and Evaluation

[04_modeling.ipynb](notebooks/04_modeling.ipynb)

The following models are evaluated against the traditional Altman Z-score benchmark:

- Logistic Regression
- Random Forest
- Histogram-based Gradient Boosting

Models are compared using different combinations of accounting, market, and macroeconomic features.

To preserve the temporal structure of the data, the following chronological split is used:

| Dataset | Fiscal Years | Firm-years |
| --- | --- | ---: |
| Training | 2010–2017 | 35,988 |
| Validation | 2018–2019 | 8,294 |
| Testing | 2020–2024 | 23,115 |

Hyperparameters are selected using the validation set. The models are then refitted using data from 2010–2019 and evaluated on the held-out test period.

Model performance is assessed using ROC-AUC, PR-AUC, top-10% bankruptcy capture, and firm-level bootstrap confidence intervals. Permutation importance and SHAP are used for model interpretation.

## Key Results

The following results compare models using accounting features and public float against the Altman Z-score benchmark.

| Model | ROC-AUC | PR-AUC | Top-10% Capture |
| --- | ---: | ---: | ---: |
| Altman Z-score | 0.756 | 0.028 | 40% |
| Logistic Regression | 0.868 | 0.072 | 65% |
| Random Forest | 0.885 | 0.114 | 68% |
| **Gradient Boosting** | **0.902** | **0.123** | **69%** |

![Model Performance](figures/m1_test_metrics.png)

### Main Findings

- Machine learning models substantially outperform the traditional Altman Z-score.
- Accounting ratios provide most of the predictive information.
- SEC-reported public float significantly improves predictive performance.
- Macroeconomic indicators provide no consistent additional improvement.
- Gradient boosting using accounting ratios and public float identifies approximately 69% of bankruptcies among the highest-risk 10% of firm-years.

Limited historical stock-price coverage for bankrupt firms and changes in bankruptcy rates remain important limitations.

## Getting Started

### Install Dependencies

Run the following command from the repository root:

```bash
pip install -r requirements.txt
```

### Collect Raw Data

```bash
python notebooks/01_collect_data.py all --user-agent "Your Name your.email@example.com"
```

The collected data will be saved in `data/raw/`.

### Run the Analysis

Open Jupyter Notebook or JupyterLab:

```bash
jupyter lab
```

Execute the notebooks in the following order:

1. `02_wrangling.ipynb`
2. `03_eda.ipynb`
3. `04_modeling.ipynb`

If the processed datasets are already available, the exploratory analysis and modeling notebooks can be executed directly.

The reported results are based on the November 2026 data snapshot. Recollecting data from the original sources may produce slightly different results.

## Project Reports

The complete methodology, statistical analysis, results, and discussion are available in the project reports.

- [Project Proposal](reports/project_proposal.docx)
- [Progress Report](reports/progress_report.pdf)
- [Final Report](reports/final_report.pdf)
