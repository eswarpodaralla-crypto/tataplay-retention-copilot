# Tata Play Subscriber Retention & Support Copilot

## Overview

An end-to-end data science and AI proof of concept for subscriber retention and customer support. Part A cleans the source data and builds a SQLite database; Part B predicts April 2026 churn; Part C segments subscribers and estimates revenue at risk; Part D classifies tickets, validates structured extractions, answers policy questions using retrieval, and produces policy-compliant retention briefs. All data, pricing and policies are synthetic and fictional. Monetary values are in INR.

## Reproduce

Run these numbered commands from the repository root using Windows PowerShell and Python 3.12. The virtual environment does not need to be activated. Python 3.11 is also permitted by the brief, but the recorded results were obtained on Python 3.12.10. Internet access is needed initially to install dependencies and download the free embedding model. No paid service, account or API key is required for the default mock mode.

1. `python -m venv .venv`
2. `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
3. `$env:LLM_MODE = "mock"`
4. `.\.venv\Scripts\python.exe generate_data.py`
5. `.\.venv\Scripts\python.exe part_a.py`
6. `.\.venv\Scripts\python.exe part_b.py`
7. `.\.venv\Scripts\python.exe part_c.py`
8. `.\.venv\Scripts\python.exe llm_client.py`
9. `.\.venv\Scripts\python.exe part_d2.py`
10. `.\.venv\Scripts\python.exe part_d3.py`
11. `.\.venv\Scripts\python.exe part_d4.py`
12. `.\.venv\Scripts\python.exe copilot.py`

The scripts regenerate the clean data and database under `data/` and the deliverables under `outputs/`. The first embedding-model load may require a download.

Recorded dependency versions (from the committed `requirements.txt`):

| Package | Version |
|---|---|
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |
| pydantic | 2.14.4 |
| langchain-core | 1.9.1 |
| chromadb | 1.5.9 |
| sentence-transformers | 6.3.0 |
| joblib | 1.6.0 |
| torch (embedding dependency) | 2.15.0 |
| requests | 2.34.2 |

The numerical results below are from the recorded project runs, not copied reference scores. The duplicate B6 execution block was removed after those runs; a clean-clone rerun is needed to verify the revised workflow. Minor estimator or embedding differences can occur across library builds.

## Part A

### A1. Setup and generation

The supplied `generate_data.py` and `mock_llm.py` are retained unchanged in content. Dependencies were recorded with `pip freeze`. `.gitignore` excludes the virtual environment, `.env`, and `__pycache__/`.

| Generated dataset | Count |
|---|---:|
| Raw subscribers | 2415 |
| Raw recharges | 13055 |
| Tickets | 150 |
| Policy files | 5 |

### A2. Raw table audit

| Dataset | Rows | Columns | Exact duplicates | Distinct IDs |
|---|---:|---:|---:|---:|
| Subscribers | 2415 | 17 | 15 | 2400 |
| Recharges | 13055 | 6 | 60 | 12995 |
| Plans | 6 | 5 | — | — |

**Subscribers:**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**Recharges:**

| Column | Data type | Missing count | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

| Additional raw audit finding | Count |
|---|---:|
| Ages outside 10–100 | 6 |
| Distinct city spellings | 22 |
| Distinct auto-renew spellings | 6 |
| Non-numeric recharge amounts | 366 |
| Distinct recharge status spellings | 6 |
| Orphan recharge rows | 10 |

### A3. Subscriber cleaning

Trim spaces and normalize case before mapping Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, and Hyd to Hyderabad. Normalize auto-renew to Yes/No. Remove exact duplicates and replace impossible ages with missing values.

| Cleaning rule/result | Count |
|---|---:|
| Exact duplicates removed | 15 |
| City values corrected | 892 |
| Auto-renew values corrected | 695 |
| Invalid ages converted to missing | 6 |
| Clean subscriber rows | 2400 |
| Missing ages remaining | 104 |
| Missing payment modes remaining | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

Auto-renew distribution: No = 1355; Yes = 1045.

### A4. Recharge cleaning

| Rule/result | Count |
|---|---:|
| Exact duplicates removed | 60 |
| Orphan rows removed | 10 |
| Status values converted to lowercase | 5099 |
| Invalid amounts rebuilt using monthly recharge | 364 |
| Dates parsed | 12985 |
| Clean recharge rows | 12985 |
| Successful recharges | 11442 |
| Failed recharges | 1422 |
| Pending recharges | 121 |
| Total successful recharge amount (INR) | 6457573 |
| Plans copied unchanged | 6 |

No missing value is imputed in Part A: imputation is deferred until the training-only preprocessing pipeline in Part B to avoid leakage. Invalid textual amounts are repaired using the specified subscriber recharge value, not statistical imputation. Clean tables are saved to `data/clean/`.

### A5. SQLite and SQL results

The database `data/tataplay.db` contains subscribers (2400 rows), recharges (12985 rows), and plans (6 rows). All four queries in `sql/queries.sql` were run from Python.

**Q1 — Revenue by plan (successful recharges):**

| Plan | Revenue (INR) | Mean recharge (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.60 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.30 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |

Premium revenue was independently confirmed with pandas groupby: INR 1471199.

**Q2 — No successful recharge:** 76 subscribers, including 68 with zero tenure. A LEFT JOIN preserves subscribers without a successful recharge so that unmatched rows can be identified. An INNER JOIN would silently exclude all 76 because there is no matching successful recharge.

**Q3 — City rankings:**

| City | RANK = 1 | ROW_NUMBER = 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

First four Kolkata rows:

| Subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6876 | 1 | 1 | 1 |
| TP00917 | 6876 | 1 | 1 | 2 |
| TP00143 | 6582 | 3 | 2 | 3 |
| TP01355 | 6582 | 3 | 2 | 4 |

Use RANK for top spenders with ties; ROW_NUMBER excludes tied winners, whereas DENSE_RANK also identifies all tied first-place winners but differs from RANK in subsequent positions.

**Q4 — Running total for TP00010:**

| Recharge ID | Date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1494 |
| R000057 | 2026-02-15 | 498 | 1992 |
| R000058 | 2026-03-13 | 498 | 2490 |

Five rows; final total INR 2490.

## Part B

### B1. Problem framing

| Question | Answer |
|---|---|
| What decision is driven? | Prioritize subscribers likely to cancel in April 2026. |
| Who acts, and how? | The retention desk contacts high-risk subscribers with suitable offers. |
| Exact target column | `churned` |
| Target type | Binary category: 0 retained, 1 churned; supervised classification. |
| Cost of mistakes | False negative INR 1200; false positive INR 300. |

| Class | Count | Proportion |
|---|---:|---:|
| Retained | 1886 | 78.58% |
| Churned | 514 | 21.42% |
| Total | 2400 | 100% |

### B2. Feature engineering, split and leakage

The three recharge features computed as of 2026-03-31 from the six-month observation window are `n_success_6m`, `n_failed_6m` and `recency_days`. The two counts are zero when no matching recharges exist; recency is missing when no successful recharge exists.

| Feature summary | Count |
|---|---:|
| Numeric features | 12 |
| Categorical features | 4 |
| Total input features | 16 |
| Missing recency values | 76 |

The numeric features are tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m and recency_days. The categorical features are city, plan_id, payment_mode and auto_renew.

The test set is held out first (20%), then the remaining data is split with validation fraction 0.25. Both splits use stratification and random_state=42. No subscriber IDs overlap.

| Set | Rows | Churners | Churn % |
|---|---:|---:|---:|
| Train | 1440 | 308 | 21.39 |
| Validation | 480 | 103 | 21.46 |
| Test | 480 | 103 | 21.46 |

Training learns preprocessing/model parameters, validation selects the alert threshold and final model, and test data is reserved for final evaluation after selection.

| Leakage experiment on validation | Accuracy | Churn F1 |
|---|---:|---:|
| With leakage | 0.983 | 0.961 |
| Without leakage | 0.823 | 0.514 |

The leaky experiment adds `closure_request_logged` as a categorical feature and `next_cycle_recharge_inr` as a numeric feature; missing next-cycle amounts are handled by the pipeline's median imputer, not replaced with zero. These two columns are unavailable at the March prediction cutoff, so their impressive scores do not represent deployable performance. Both are excluded from the final churn model and all non-leakage experiments.

### B3. Training-only preprocessing

One ColumnTransformer design applies median imputation and StandardScaler to numerical columns, and most-frequent imputation and OneHotEncoder(handle_unknown="ignore") to categorical columns. Each model pipeline fits its own preprocessing on training rows (or training folds) only.

| Statistic | Observed |
|---|---:|
| Original features | 16 |
| Transformed features | 31 |
| Learned median age | 38.0 |
| Training scaler mean tenure | 22.65 |
| Full-data mean tenure | 22.46 |
| Missing transformed training values | 0 |
| Missing transformed validation values | 0 |

The two means differ because training rows are a subset of the full dataset. The full-data mean is reported for comparison, not used to fit the scaler.

### B4. Baselines and overfitting

| Model | Validation accuracy | Precision | Recall | Validation F1 | Training accuracy |
|---|---:|---:|---:|---:|---:|
| Majority class | 0.785 | — | — | 0.000 | — |
| Logistic Regression | 0.833 | 0.646 | 0.495 | 0.560 | — |
| Unrestricted Decision Tree | — | — | — | 0.459 | 1.000 |
| Default Random Forest | — | — | — | 0.514 | 1.000 |

| Tree depth | Training accuracy | Validation F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.862 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Best validation depth: 6. Increasing training accuracy accompanied by declining validation F1 after depth 6 indicates overfitting. A greedy tree can keep splitting on increasingly specific training patterns, including noise, rather than learning rules that generalize.

### B5. Cross-validation

GridSearchCV uses F1 scoring and StratifiedKFold(n_splits=5, shuffle=True, random_state=42) on training rows only. Logistic C grid: 0.01, 0.1, 1, 10, 100. Forest grids: n_estimators 50, 100, 150; max_depth 3, 4, 5, 6, 8; max_features 3, 4, 5.

| Model | Best parameters | Combinations | CV fits | Mean CV F1 | SD |
|---|---|---:|---:|---:|---:|
| Logistic Regression | C=100 | 5 | 25 | 0.507 | 0.035 |
| Random Forest | depth=8, max_features=5, trees=100 | 45 | 225 | 0.439 | 0.061 |

Logistic Regression is more consistent across folds because its F1 standard deviation is lower; this indicates less sensitivity to the particular training/validation fold.

### B6. Financial threshold and held-out evaluation

Cost = 1200 × FN + 300 × FP. Both tuned models were evaluated on validation thresholds 0.10 to 0.90 in steps of 0.05.

| Threshold | Logistic validation cost (INR) | Forest validation cost (INR) |
|---:|---:|---:|
| 0.10 | 65400 | 76800 |
| 0.15 | 61200 | 63600 |
| 0.20 | 56400 | 55800 |
| 0.25 | 60600 | 54300 |
| 0.30 | 61500 | 53100 |
| 0.35 | 62400 | 58800 |
| 0.40 | 63900 | 58200 |
| 0.45 | 66600 | 66000 |
| 0.50 | 72300 | 75600 |
| 0.55 | 75300 | 89700 |
| 0.60 | 79500 | 100500 |
| 0.65 | 80400 | 107100 |
| 0.70 | 85800 | 109200 |
| 0.75 | 88500 | 118800 |
| 0.80 | 91800 | 122400 |
| 0.85 | 98400 | 122400 |
| 0.90 | 109200 | 123600 |

| Model | Best validation threshold | Minimum validation cost (INR) |
|---|---:|---:|
| Logistic Regression | 0.20 | 56400 |
| Random Forest | 0.30 | 53100 |

Random Forest was selected before looking at test results because its validation cost was INR 3300 lower than that of Logistic Regression. Logistic Regression is easier to explain through signed coefficients and is more consistent in cross-validation, but cost minimization is the business objective. The forest can capture nonlinear relationships and has useful global feature importances, although these are not individualized or causal explanations. Its validation-cost advantage justifies the additional complexity for this experiment, with the caveat that the retention desk still needs interpretable reasons for action.

**Recorded held-out test results at the validation-selected thresholds:**

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51000 |
| Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54900 |

| Strategy/metric | Result |
|---|---:|
| No action cost (INR) | 123600 |
| Offer everybody cost (INR) | 113100 |
| Selected Random Forest cost (INR) | 54900 |
| Cost saved versus no action (INR) | 68700 |
| Cost reduction | 55.58% |

| Required test criterion | Actual | Pass |
|---|---:|---|
| Cost <= INR 74160 | 54900 | Yes |
| Recall >= 0.55 | 0.7184 | Yes |
| F1 >= 0.50 | 0.6066 | Yes |

The lower Logistic Regression test cost does not change the selection made on validation. A redundant B6 evaluation block in the original script was identified and removed; the recorded duplicate results were identical and were not used to retune the model.

### B7. Interpretation, persistence and scores

| Top Random Forest feature | Importance |
|---|---:|
| num__support_calls_90d | 0.1961 |
| num__recency_days | 0.0906 |
| num__tenure_months | 0.0818 |
| num__n_success_6m | 0.0786 |
| num__hd_hours_per_week | 0.0668 |

| Logistic Regression feature | Coefficient | Business reading |
|---|---:|---|
| num__tenure_months | -0.5112 | Longer subscriber relationships are associated with lower churn. |
| num__support_calls_90d | +1.0747 | More support calls may indicate dissatisfaction and higher churn. |
| num__n_failed_6m | +0.2111 | Payment failures may indicate greater cancellation risk. |

Importance and coefficient signs describe model associations, not causal effects. The selected pipeline is stored in `outputs/churn_model.joblib`; reloaded probabilities and predictions matched the originals exactly in the recorded run. `outputs/model_metadata.json` records model selection and threshold. `outputs/test_scores.csv` contains 480 rows with subscriber_id, churn_probability and churned.

No imputer, scaler, encoder or threshold search was fitted using test rows. Order: hold out test, split development data, fit training pipelines and cross-validation, select on validation, evaluate on test, save/reload and verify predictions.

## Part C

### C1. K-means

Scale tenure_months, hours_watched_per_week and monthly_recharge_inr for all 2400 subscribers with StandardScaler. KMeans uses n_init=10 and random_state=42. Churn labels are excluded from clustering.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.219 | 0.420 |
| 3 | 2812.958 | 0.346 |
| 4 | 2193.933 | 0.340 |
| 5 | 1781.092 | 0.343 |
| 6 | 1502.476 | 0.344 |
| 7 | 1292.830 | 0.364 |
| 8 | 1191.417 | 0.336 |

More centroids reduce within-cluster squared distances, explaining the lower inertia at K=8; K=2 has the best silhouette here because it captures the broadest separation. Neither measure alone determines business usefulness. K=4 balances diminishing inertia, a silhouette comparable with K=3 and K=5, and four actionable customer profiles.

### C2. Segment profiles and manual assignment

| ID | Segment | Size | Mean tenure | Mean hours | Mean recharge (INR) | Churn % | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Budget | 593 | 23.58 | 7.08 | 301.33 | 22.43 | Affordable plans |
| 1 | Established | 543 | 34.16 | 22.24 | 559.73 | 13.44 | Relevant upgrades |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.62 | Personalized loyalty benefits |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78 | Prioritize retention |

Premium has the highest mean recharge; At-Risk has the highest churn rate. Churn is used only to describe clusters. Cluster IDs are arbitrary, not ordinal.

New subscriber input: (4 months, 15 hours, INR 520). Fitted scaler means: (22.46, 18.35920833, 557.30125); standard deviations: (15.30335148, 10.41354319, 261.0459404). Applying (x − mean)/SD gives (−1.2063, −0.3226, −0.1429).

| Cluster | Centroid in scaled coordinates | Euclidean distance |
|---|---|---:|
| Budget | (0.0734, −1.0834, −0.9806) | 1.7083 |
| Established | (0.7629, 0.3727, 0.0075) | 2.0937 |
| Premium | (0.7673, 1.4673, 1.4749) | 3.1170 |
| At-Risk | (−1.0560, −0.3379, −0.1667) | 0.1529 |

The nearest centroid is At-Risk (ID 3), and KMeans.predict also returned ID 3. `outputs/segments.csv` has 2400 rows with subscriber_id, segment_id, segment_name.

### C3. Correlation and spend regression

| Pearson correlation | Weekly hours | HD hours | Sports hours | Channels |
|---|---:|---:|---:|---:|
| Weekly hours | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels | 0.938 | 0.921 | 0.891 | 1.000 |

The five pairs with absolute correlation > 0.9 are weekly hours–HD (0.979), weekly hours–sports (0.947), weekly hours–channels (0.938), HD–sports (0.927), and HD–channels (0.921).

Next-cycle recharge regression uses only the 1886 retained subscribers (1508 train, 378 test; random_state=42). The seven predictors are monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d. Each pipeline scales inputs; Ridge and Lasso use five-fold GridSearchCV with R² scoring and alpha grid 0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100.

| Model | Best alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | 0.9941 | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.10 | 0.9941 | 0.993 | 20.1135 | 24.6488 |

| Lasso predictor | Coefficient |
|---|---:|
| monthly_recharge_inr | 269.59999 |
| tenure_months | 0.00000 |
| hours_watched_per_week | 0.00000 |
| hd_hours_per_week | 30.98026 |
| sports_hours_per_week | 23.86719 |
| channels_watched | 0.00000 |
| support_calls_90d | -0.93093 |

Exactly zero coefficients: tenure_months, hours_watched_per_week and channels_watched. L1 regularization encourages sparsity by shrinking some coefficients to zero. Overlapping information from correlated features can be represented by other retained predictors, allowing Lasso to drop redundant ones without much loss in accuracy.

**Coefficient stability:** five 80% training subsamples with seeds 0–4; Ridge alpha=30 for this experiment. Coefficients are for hours_watched_per_week on standardized data.

| Subsample | Linear coefficient | Ridge coefficient |
|---:|---:|---:|
| 1 | -5.7315 | 13.2598 |
| 2 | -1.7122 | 15.5537 |
| 3 | -4.8386 | 13.5812 |
| 4 | -7.7364 | 13.0237 |
| 5 | -4.7335 | 13.7861 |
| Population SD (ddof=0) | 1.9451 | 0.8955 |

Ridge reduces coefficient variability in these subsamples. Individual unregularized coefficients are sensitive to correlated predictors and should not be interpreted as reliable independent effects.

### C4. Revenue at risk

For every Part B test subscriber, including churners, multiply the saved churn probability by the best Ridge prediction of next-cycle recharge. Rank by the resulting expected revenue at risk.

| Result | Value |
|---|---:|
| Test subscribers evaluated | 480 |
| Priority records exported | 15 |
| Actual churners among top 15 | 12 |
| Churn rate among top 15 | 80.00% |
| Overall churn rate | 21.42% |
| Sum of revenue at risk (INR) | 8716.53 |

`outputs/retention_priority.csv` has subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name and churned. It meets the minimum of nine churners. The priority list uses test-set subscribers whose outcomes are already known; it illustrates the method and is not a forward-looking evaluation.

## Part D

### D1. Reliable client

`llm_client.py` sends an OpenRouter-compatible payload with model openai/gpt-4o-mini, default temperature 0.0 and maximum output tokens 300. It returns the text for HTTP 200, raises immediate errors for 400/401/404, retries only 429 at most three times (0.05, 0.10 and 0.20 seconds), and warns for finish_reason="length". Default mode uses `mock_llm`; its reset function is used before demonstrations. Optional live mode is enabled through `LLM_MODE=live`, with `OPENROUTER_API_KEY` supplied via the environment; no live calls or credentials are needed for grading.

| Demonstration | Observed result |
|---|---|
| Missing Authorization | 401 |
| Wrong URL | 404 |
| max_tokens=3 | finish_reason=length; warning; truncated text: I am |
| Name without history | I do not know your name. |
| Name with history | Your name is Asha. |
| Successful requests | 30 |
| Recovered rate limits | 3 |
| Total POST calls | 33 |

### D2. Prompt engineering

Evaluate the 146 readable tickets from 150 total, using ChatPromptTemplate, the custom client invocation and StrOutputParser. The weak prompt asks only for ticket classification; the strong prompt defines the support role, the four valid labels (billing, signal, plan_change, cancellation) and requires only the label. The few-shot prompt adds all 13 supplied Ticket/Label examples to the strong prompt.

| Prompt | Valid labels | Correct | Accuracy | Recovered 429 |
|---|---:|---:|---:|---:|
| Weak | 0 | 0 | 0.00% | 18 |
| Zero-shot | 146 | 123 | 84.25% | 18 |
| Few-shot | 146 | 142 | 97.26% | 18 |

| Ticket | Actual text | True label | Few-shot label |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

All four remaining errors involve competing intents or negation. Add examples that distinguish the primary requested action from contextual mentions, including negation. Route genuinely ambiguous tickets for clarification or human review. Chain-of-thought prompting may justify its extra cost for complex multi-step reasoning where intermediate reasoning improves reliability. For this constrained four-label task, returning only a label is sufficient and saves tokens.

`outputs/ticket_classification.csv` contains 146 rows.

### D3. Validated extraction

TicketRecord validates optional subscriber_id, category in {billing, signal, plan_change, cancellation, other}, integer urgency 1–5, and boolean wants_refund. PydanticOutputParser validates responses; invalid outputs receive up to two retries with VALIDATION ERROR feedback, and persistent failures become manual_review rather than crashing the run.

| Hand-made test | Result |
|---|---|
| urgency="3" | Integer 3 |
| urgency=9 | urgency: less_than_equal |
| category="refund" | category: literal_error |

| Extraction outcome | Count |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Valid after two retries | 0 |
| Manual review | 4 |
| Total valid | 146 |
| First-attempt failures | 32 |
| Invalid JSON | 16 |
| Chatty prose (invalid JSON) | 12 |
| Unreadable (invalid JSON) | 4 |
| Schema errors | 16 |
| Invalid urgency | 6 |
| Invalid category | 10 |
| Recovered rate limits | 23 |
| Refund requests among valid records | 31 |
| Null subscriber IDs among valid records | 75 |

Manual-review ticket IDs: T0018, T0059, T0104, T0141. In production, a support agent would inspect and correct these records or ask the customer for clarification. The recorded extraction completed without crashing; `outputs/ticket_extractions.jsonl` has 150 records.

### D4. Policy retrieval and grounded answers

Use five policy files, character-based overlapping chunks, SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2"), in-memory ChromaDB and explicit cosine distance. Similarity = 1 − distance. Retrieval returns top three chunks with text, source and similarity.

| Policy file | 400/60 chunks | 200/30 chunks |
|---|---:|---:|
| cancellation_policy.txt | 2 | 4 |
| plan_change_policy.txt | 3 | 5 |
| recharge_and_refund_policy.txt | 3 | 6 |
| retention_offers_policy.txt | 3 | 5 |
| technical_support_policy.txt | 2 | 5 |
| Total | 13 | 25 |

| Standard retrieval/evaluation result | Value |
|---|---:|
| Evaluation questions | 16 |
| Answerable | 12 |
| Unanswerable | 4 |
| Correct top-1 policy file | 12/12 |
| Correct policy file in top 3 | 12/12 |
| Keyword baseline top-1 | 9/12 |
| Answerable similarity range | 0.3340–0.6366 |
| Answerable mean similarity | 0.5135 |
| Rejection threshold | 0.3188 |
| Separation margin | 0.0303 |
| Correct grounded answers | 12/12 |
| Exact fallback answers | 4/4 |
| Distinct ungrounded responses across 16 questions | 1 |

| Unanswerable question | Top-1 similarity |
|---|---:|
| Who won the cricket world cup final? | 0.0694 |
| Give me a recipe for paneer butter masala. | -0.0466 |
| Does the company offer a student discount? | 0.2954 |
| Is international roaming available on the mobile app? | 0.3037 |

Semantic embeddings recover paraphrases even when policy terminology differs from the question. The keyword baseline relies on overlapping words and misses some of these paraphrases. International roaming on the mobile app is the nearest unanswerable question because it uses service-related language similar to telecom policies, although the policies do not cover roaming. The threshold is the midpoint of the lowest answerable and highest unanswerable similarities; the separation margin is only 0.0303, so an independent embedding build or dataset could change a borderline decision.

Below threshold, `answer()` returns exactly `I don't have enough information to answer that.` without calling the LLM. Above threshold, it passes retrieved policy chunks and source names as context and instructs the model to use only that context. The ungrounded prompt returned the same invented response for all 16 questions: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."

| Answerable topic | Expected fact found in standard grounded answer |
|---|---|
| Failed debit refund | 5 working days |
| Cash recharge refund | 10 working days |
| Wrong subscriber ID transfer | 24 hours |
| Auto-renew failure | twice |
| Downgrade | next billing cycle |
| Add-on packs | maximum of 3 |
| HD box swap | INR 250 |
| Long-tenure high-risk discount | 15 percent |
| Repeat retention offer | 180 days |
| Pixelation remote refresh | 2 hours |
| Premium engineer visit | 24 hours |
| Set top box non-return charge | INR 1,000 |

| Chunk size | Overlap | Chunks | Facts in top 3 | Correct grounded answers |
|---:|---:|---:|---:|---:|
| 400 | 60 | 13 | 12/12 | 12/12 |
| 200 | 30 | 25 | 11/12 | 8/12 |

Smaller chunks can split policy conditions from their associated benefits. They also truncate sentences, reducing the context available to the model even when the correct fact occurs somewhere in the retrieved chunks.

`outputs/rag_eval.csv` contains 16 rows and the required question, expected_file, top1_source, top1_similarity, hit_at_3, grounded_answer and ungrounded_answer columns. `outputs/rag_threshold.txt` records the calibrated threshold.

### D5. Integrated retention copilot

`copilot.py` retrieves facts using SQL, rebuilds the Part B feature row using `features.py`, loads the saved churn model and checks probability agreement to four decimals. It reads the segment and priority outputs, retrieves three relevant policy chunks, asks for one JSON brief, validates with RetentionBrief, and checks subscriber ID, risk band, policy source and prescribed offer.

| Risk band | Probability rule | Count |
|---|---|---:|
| High | >= 0.40 | 14 |
| Medium | >= 0.20 and < 0.40 | 1 |
| Low | < 0.20 | 0 |

| Risk and facts | Recommended action | Count |
|---|---|---:|
| High, at least 3 failed recharges | Auto-renew setup call and 7-day grace extension | 4 |
| High, otherwise tenure >= 12 months | 15% loyalty discount on next three recharges | 4 |
| High, otherwise | Free add-on pack for 2 months | 6 |
| Medium or Low | No retention offer | 1 |

| Acceptance check | Result |
|---|---|
| Subscribers processed | 15 |
| Validated briefs | 15 |
| Probability matches to four decimals | 15/15 |
| Policy-compliant actions | 15/15 |
| Policy source retention_offers_policy.txt | 15/15 |
| Manual review | 0 |
| Recovered rate limits | 1 |

The recorded counts are based on this model's probabilities, not the illustrative reference distribution. TP01015 has probability 0.4021 and is therefore High risk. `outputs/retention_briefs.jsonl` contains 15 records with the facts and validated brief.

## Limitations and Next Steps

### Limitations

1. Synthetic data: generated customer behavior and fictional policies may not represent actual subscribers.
2. Single observation window: only one six-month feature window and one churn month are used; seasonality is not evaluated.
3. Deterministic mock LLM: the observed classifier and extraction results do not establish real LLM reliability.
4. Retrospective priority list: outcomes are already known for the selected Part B test subscribers, and the separate spend regression can include retained subscribers from that population during training. A prospective evaluation with temporally independent training and scoring is needed.
5. Thin retrieval margin: the 0.0303 separation was calibrated on the same small set of 16 questions; generalization to new queries is untested.
6. No external validation: the churn model has not been independently validated on real subscriber datasets.
7. Limited policy coverage: five policy documents cannot address all possible support questions or establish complete offer eligibility.
8. Revenue predictions and cost savings are estimates under assumed costs, not observed savings or causal intervention effects.

### Next Steps

1. Validate on real, properly governed subscriber data and a later observation window.
2. Monitor temporal performance, calibration and drift.
3. Evaluate additional prediction-time customer behavior features.
4. Test retention interventions prospectively, with independent evaluation and eligibility checks.
5. Compare real LLM performance with the deterministic mock under controlled conditions.
6. Expand policy coverage and recalibrate retrieval on independent questions.
7. Implement human review, security controls and operational monitoring before deployment.

This project is a reproducible proof-of-concept design, not a production-ready system. Fresh-environment reproduction of the revised code remains to be confirmed.
