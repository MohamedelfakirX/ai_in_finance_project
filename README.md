# US Treasury Yield Curve Forecasting at 3- and 6-Month Horizons

*A comparison of econometric, machine learning, and deep learning models across monetary policy regimes*

---

## 1. Project Information

- **Project title:** US Treasury Yield Curve Forecasting at 3- and 6-Month Horizons: A Comparison of Econometric, Machine Learning, and Deep Learning Models Across Monetary Policy Regimes
- **Group:** Group 10
- **Group members:** Antoine, Charbel, Reda and Paul
- **Course:** AI in Finance
- **Instructors:** Nicolas de Roux and Mohamed El Fakir
- **Submission date:** 6 December 2026

---

## 2. Project Description

The US Treasury yield curve is central to fixed-income markets. Changes in interest rates affect bond prices, financing costs, and the exposure of portfolios to interest-rate risk. Forecasting the shape of the curve several months ahead is difficult, particularly when monetary policy changes direction.

We study **3- and 6-month-ahead forecasts of the US Treasury yield curve**, comparing an econometric model with machine learning and deep learning approaches. We also examine how their forecasting performance varies across monetary policy regimes.

The question has practical relevance. **Bond portfolio managers** may use forecasts at different maturities when assessing duration and yield-curve exposure. **Risk managers** need to understand how short- and long-term rates could move relative to one another, while **fixed-income analysts** follow changes in the curve's level, slope, and curvature to interpret market conditions. 

---

## 3. Project Goal

The main goal is to establish whether more sophisticated methods improve on a **Random Walk**, which assumes that the future yield curve will remain at its latest observed level.

We address four questions:

1. Do Dynamic Nelson–Siegel with VAR(1), XGBoost, or a GRU predict yields more accurately than the Random Walk?
2. Does predictability differ across the ten maturities, from 3 months to 30 years?
3. How does forecast accuracy change between the 3- and 6-month horizons?
4. Are the findings consistent during monetary tightening, easing, and stable-rate periods?

---

## 4. Task Definition

- **Task type:** Supervised regression for multivariate financial time-series forecasting.
- **Input variables:** Historical US Treasury yields from FRED and, depending on the model, their Nelson–Siegel representation and past-derived features. The FRED Effective Federal Funds Rate (DFF) is used to study monetary regimes, **not as a forecasting input**.
- **Target variable:** The ten US Treasury yields observed **3 or 6 months after each forecast origin**.
- **Evaluation metric:** Root Mean Squared Error (**RMSE**), expressed in basis points (bp), compared with the Random Walk benchmark.

---

## 5. Dataset Description

### Dataset Overview

We use daily US Treasury constant-maturity yield series and the Effective Federal Funds Rate from **FRED** and rates are expressed as **percent per year**. The study covers **January 2006 to October 2026**.

| Item | Verified dataset content |
|---|---|
| Number of samples | **250 complete monthly yield curves** (January 2006–October 2026) |
| Original Treasury observations | **5,435 daily dates**, with ten maturity columns |
| Monetary-policy observations | **7,609 daily dates** for DFF |
| Number of original forecasting variables | **10 Treasury yield maturities**, three Nelson–Siegel factors are estimated from them |
| Additional analysis series | **1 series DFF**, used for monetary-regime classification |
| Target | Future yields at the same ten maturities, at **3 and 6 months** |
| Data source | [FRED US Treasury yields (example: DGS10)](https://fred.stlouisfed.org/series/DGS10) and [FRED Effective Federal Funds Rate (DFF)](https://fred.stlouisfed.org/series/DFF) |

Each row of `data/processed/monthly_yields.csv` represents **one month and one complete cross-section of ten Treasury yields**. The monthly sample contains 250 rows and ten numerical yield columns, plus the month index.

### Feature Description

| Feature | FRED code(s) | Description | Type |
|---|---|---|---|
| 3M, 6M, 1Y | `DGS3MO`, `DGS6MO`, `DGS1` | Short-term Treasury yields | Numerical time series (%) |
| 2Y, 3Y, 5Y, 7Y | `DGS2`, `DGS3`, `DGS5`, `DGS7` | Intermediate maturities | Numerical time series (%) |
| 10Y, 20Y, 30Y | `DGS10`, `DGS20`, `DGS30` | Long-term Treasury yields | Numerical time series (%) |
| Nelson–Siegel level | Derived from ten yields | Overall height of the yield curve | Numerical time series |
| Nelson–Siegel slope | Derived from ten yields | Relative position of shorter and longer rates | Numerical time series |
| Nelson–Siegel curvature | Derived from ten yields | Shape of the intermediate part of the curve | Numerical time series |
| Effective Federal Funds Rate | `DFF` | Observed effective overnight policy-market rate | Numerical time series (%) |

### Target Variable

For every forecast month **t**, the target is the **ten-dimensional vector of Treasury yields at month t + h**, where **h = 3 or 6 months**. Each target value is a continuous interest rate expressed in percent. The Nelson–Siegel-based approaches forecast future factor values or changes as an intermediate step, but **all models are evaluated on the same ten reconstructed or directly predicted yields**.

### Data Types

- **Dates:** daily date index in the raw data and a monthly time index in the modeling dataset.
- **Treasury yields and DFF:** continuous numerical values in percent.
- **Nelson–Siegel factors and derived features:** continuous numerical time series.
- **Monetary regimes:** categorical labels (`Tightening`, `Easing`, `Stable`) used for evaluation, not as model targets.

### Data Distribution

The yield distributions vary materially with maturity and are not well summarized by a single normal distribution. In the **250 monthly observations**:

| Maturity | Minimum | Mean | Maximum |
|---|---:|---:|---:|
| 3M | 0.00% | 1.77% | 5.59% |
| 10Y | 0.55% | 2.95% | 5.29% |
| 30Y | 1.20% | 3.54% | 5.64% |

The 3-month yield is positively skewed (sample skewness approximately **0.71**), whereas the 10-year distribution is much closer to symmetric (approximately **0.07**). The range of short rates reflects both near-zero-rate periods and substantial tightening episodes. These differences matter when comparing forecasting errors across maturities.

### Data Quality

The raw Treasury file contains **223 dates on which all ten yields are missing** and **no dates on which only some maturities are missing**. Such gaps are consistent with non-trading days and market holidays, they are not treated as observations of zero interest rates.

After selecting one complete curve per month, the final dataset contains **250 consecutive months**, **no missing yields**, and **no duplicate months**. Large market moves are retained rather than removed as statistical outliers, since they can represent genuine economic events.

---

## 6. Data Preprocessing

The preprocessing was designed to keep all ten maturities aligned and to prevent future information from entering a forecast.

1. **Daily-to-monthly conversion.** For each month, we select the **last trading date with all ten Treasury yields available**. We do not fill missing market observations using subsequent data. This gives one internally consistent yield curve per month.
2. **Data-quality checks.** We verify the maturity columns, chronological ordering, duplicate months, and missing values before modeling. We retain genuine rate movements rather than deleting economically meaningful extremes.
3. **Nelson–Siegel estimation.** We fit the yield curve each month with three factors: **level, slope, and curvature**. The decay parameter is fixed at **λ = 0.0609** (maturities measured in months); the factors are estimated by least squares. 
4. **Feature engineering.** For XGBoost, we construct the current factors, lags of **1, 3, 6, and 12 months**, factor changes over **1 and 3 months**, and **6-month rolling standard deviations** of monthly factor changes. For the GRU, each input is a chronological sequence of **12 months × 3 factors**. All lagged and rolling features use information available at the forecast date.
5. **Scaling.** We use `StandardScaler` for GRU inputs **and factor-change targets**, fitting each scaler on the training portion only. The original yield scale is recovered when making predictions. XGBoost and the econometric model are not unnecessarily standardized.
6. **Monetary regime labels.** Independently of forecasting, we calculate changes in FRED `DFF` over the previous **three completed months**, using a **one-month reporting lag**. A change greater than **+0.20 percentage points** indicates `Tightening`, below **−0.20** indicates `Easing`, and values between these thresholds indicate `Stable`.

---

## 7. Modeling Approach

### Chosen Models

| Model | Family | Forecasting principle | Reason for inclusion |
|---|---|---|---|
| **Random Walk** | Benchmark | Uses the latest observed ten-maturity curve as the prediction for t + h | Provides a transparent and demanding reference for persistent rates |
| **Dynamic Nelson–Siegel + VAR(1)** | Econometrics | Models the joint dynamics of the three factors with a one-lag VAR, then reconstructs yields | Interpretable term-structure model |
| **XGBoost** | Machine learning | Uses **three separate boosted-tree regressors** to forecast future changes in each Nelson–Siegel factor | Tests nonlinear relationships between lagged factors and future changes |
| **GRU + Nelson–Siegel** | Deep learning | Uses a recurrent neural network to forecast factor changes from twelve months of factor history | Tests whether a sequence model improves medium-term forecasts |

The three factor-based models reconstruct forecasts for the **same ten maturities** as the Random Walk. This makes the comparison consistent.

The factor representation builds on [Nelson and Siegel (1987)](https://doi.org/10.1086/296409); the dynamic forecasting approach is related to [Diebold and Li (2006)](https://doi.org/10.1016/j.jeconom.2005.03.005). These papers motivate the economic structure of our comparison, while the code documents our specific implementation.

### Modeling Strategy

**Chronological evaluation.** We do not shuffle the monthly observations or use random train/test splits:

| Period | Dates | Role |
|---|---|---|
| Initial training | January 2006 – December 2017 (**144 months**) | Initial model development |
| Validation | January 2018 – December 2021 (**48 forecast-origin months**) | Compare alternatives before the final test |
| Test | Forecast origins from January 2022 | Evaluate out-of-sample performance on recent data |

Forecasting uses an **expanding historical window**. At a forecast origin **t**, a historical example with origin **s** is eligible for training only if its target is already known, meaning **s + h ≤ t**. The VAR(1) is re-estimated at each forecast origin; XGBoost and GRU are refitted every **six months**. For the test set, we evaluate only origins for which the actual value at t + h is present by October 2026: **55 origins at h = 3**, and **52 origins at h = 6**.

**Model settings.** The parameters are defined in `configs/project.yaml`. XGBoost uses **140 trees**, maximum depth **2**, and learning rate **0.035**, with regularization and subsampling. The GRU uses **one recurrent layer with 16 hidden units**, dropout **0.15**, and an output of three factor changes (**1,059 trainable parameters**). It is trained using an MSE loss and AdamW, for at most **75 epochs**. The most recent **15% of eligible training sequences** form an internal chronological validation set. Early stopping has patience **12**. Training and validation losses and the model weights are saved for inspection.

We **did not perform an exhaustive grid search or randomized hyperparameter search**. The models were deliberately kept relatively small given the approximately 250-month sample. The relevant evaluation is the chronological, repeated-origin backtest.

**Evaluation boundary:** The validation/test labels are assigned by **forecast origin**, not by future target month. Consequently, some forecasts made in late 2021 have targets in early 2022. These validation scores should not be interpreted as a perfectly separate, pre-2022 target-date sample. Model fitting at every origin nevertheless enforces the target-availability rule above.

### Evaluation Metrics

We use the **Root Mean Squared Error (RMSE)**, expressed in basis points (bp), as our primary evaluation metric :

\[
\mathrm{RMSE}_{\mathrm{bp}}=100\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2},
\]

A lower RMSE means better forecasts. RMSE measures the difference between predicted and actual interest rates. 

This choice is justified by three main reasons:
  - Sensitivity to large errors: Unlike MAE, RMSE penalizes large forecasting errors more heavily.
  - Financial interpretation: Unlike MSE, RMSE retains an interpretable unit, expressed here in basis points.
  - Comparability: RMSE is widely used in empirical research on yield curve forecasting.
R² was not selected as the primary metric because RMSE directly measures the magnitude of forecasting errors, making the results easier to interpret from a financial perspective.

Model performance is evaluated at 3- and 6-month forecasting horizons, across 10 maturities, and under different monetary policy regimes.

---

## 8. Project Structure

We keep calculations in reusable Python modules and use notebooks to document the analyses and explain the results. Configuration, raw data, processed data, saved forecasts, and tests have separate locations so that experiments are easier to reproduce.

```text
AI_IN_FINANCE_PROJECT/
│
├── configs/
│   └── project.yaml                   # Study periods, maturities, model parameters
│
├── data/
│   ├── raw/
│   │   ├── fred_treasury_daily.csv    # Daily FRED Treasury yields
│   │   └── fred_fed_funds_daily.csv   # Daily FRED effective Fed funds rate
│   └── processed/
│       └── monthly_yields.csv         # Complete monthly yield curves
│
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Data exploration and visualization
│   ├── 02_nelson_siegel_analysis.ipynb # Nelson-Siegel factor estimation
│   ├── 03_preprocessing.ipynb          # Data preparation and engineered features
│   ├── 04_random_walk.ipynb            # Random Walk benchmark
│   ├── 05_dns_var.ipynb                # Econometric model
│   ├── 06_xgboost.ipynb                # Machine learning model
│   ├── 07_gru_nelson_siegel.ipynb      # GRU training and predictions
│   ├── 08_model_comparison.ipynb       # Forecast accuracy by horizon and maturity
│   └── 09_monetary_regimes.ipynb       # Performance across monetary regimes
│
├── src/
│   └── yieldcurve/
│       ├── models/
│       │   ├── __init__.py
│       │   ├── random_walk.py
│       │   ├── dns_var.py
│       │   ├── xgboost_model.py
│       │   └── gru_model.py
│       ├── config.py                  # Read YAML configuration
│       ├── data.py                    # Download and load FRED data
│       ├── data_quality.py            # Validate the dataset
│       ├── nelson_siegel.py           # Estimate factors and reconstruct yields
│       ├── features.py                # Build time-series features and targets
│       ├── validation.py              # Forecast-date selection and checks
│       ├── metrics.py                 # Forecast error calculations
│       ├── regimes.py                 # Monetary-policy regime identification
│       └── plots.py                   # Reusable plotting functions
│
├── results/
│   ├── figures/                       # Saved charts
│   ├── tables/                        # Model metrics and GRU learning history
│   ├── predictions/                   # Forecasts and observed future yields
│   └── models/                        # Saved GRU model weights
│
├── tests/
│   ├── test_preprocessing.py           # Data preparation and features
│   ├── test_random_walk.py             # Random Walk behavior
│   ├── test_dns_var.py                 # Econometric model checks
│   ├── test_xgboost.py                 # XGBoost model checks
│   ├── test_gru.py                     # GRU model checks
│   ├── test_evaluation.py              # Evaluation metrics
│   └── test_regimes.py                 # Monetary regime checks
├── docs/                               # Project presentation and documentation
│
├── .gitignore                          # Files excluded from version control
├── pyproject.toml                      # Dependencies and Python package settings
├── README.md                           # Project overview and installation
└── PROJECT_GUIDELINES.md               # University project instructions
```

---

## 9. Installation

The commands below assume **Windows, PowerShell, and Python 3.11**. Run them from the project root, where `pyproject.toml` is located.

**1. Create a virtual environment**

```powershell
py -3.11 -m venv .venv
```

**2. Activate the environment**

```powershell
.\.venv\Scripts\Activate.ps1
```

**3. Install the project and notebook dependencies**

```powershell
python -m pip install -e ".[notebooks]"
```

This installs the libraries declared in `pyproject.toml` (including Pandas, NumPy, Statsmodels, Scikit-learn, XGBoost, and PyTorch) together with the local `yieldcurve` package. 

**4. Run automated tests**

```powershell
python -m pytest -q
```

Finally, select the Python interpreter or Jupyter kernel from **`.venv`** in VS Code and open the notebooks in numerical order.