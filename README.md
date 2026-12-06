# Tata Play Subscriber Retention & Support Copilot

## Overview

This project develops an integrated data science,
machine learning and generative AI solution for
subscriber retention and customer support.

The project consists of four parts:

- Part A: Data Foundation
- Part B: Churn Prediction
- Part C: Segmentation and Revenue at Risk
- Part D: Support Copilot

All datasets and policies are synthetic and fictional.
All monetary values are in INR.

## Reproduce

Requirements:

- Python 3.11 or 3.12
- Internet connection for the initial dependency
  installation and embedding model download.
- No paid API subscription or API key required.

Run the following commands from the project root
in Windows PowerShell.

1. Create the virtual environment:

   `python -m venv .venv`

2. Install dependencies:

   `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`

3. Set offline LLM execution mode:

   `$env:LLM_MODE = "mock"`

4. Generate the synthetic data:

   `.\.venv\Scripts\python.exe generate_data.py`

5. Part A - Data cleaning and SQLite:

   `.\.venv\Scripts\python.exe part_a.py`

6. Part B - Churn prediction:

   `.\.venv\Scripts\python.exe part_b.py`

7. Part C - Segmentation and revenue at risk:

   `.\.venv\Scripts\python.exe part_c.py`

8. D1 - LLM API client:

   `.\.venv\Scripts\python.exe llm_client.py`

9. D2 - Ticket classification:

   `.\.venv\Scripts\python.exe part_d2.py`

10. D3 - Structured extraction:

    `.\.venv\Scripts\python.exe part_d3.py`

11. D4 - Retrieval-augmented generation:

    `.\.venv\Scripts\python.exe part_d4.py`

12. D5 - Integrated retention copilot:

    `.\.venv\Scripts\python.exe copilot.py`

The generated deliverables are available in
the outputs directory.

The SQLite database is available at data/tataplay.db.

The embedding model may download automatically
during the first D4 execution.

Run the following commands from the project root
using Python 3.12 and Windows PowerShell:

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`

## Part A

### A1. Project Setup

A virtual environment was created and dependencies
were recorded in requirements.txt.

The supplied generate_data.py and mock_llm.py
files were used.

Data generation produced:

| Dataset | Count |
|---|---:|
| Raw subscribers | 2415 |
| Raw recharges | 13055 |
| Support tickets | 150 |
| Policy files | 5 |

### A2. Data Auditing

The raw subscriber and recharge datasets were
audited for dimensions, data types, missing values,
duplicates, invalid values and inconsistent spellings.

### A3. Subscriber Cleaning

- Exact duplicate rows were removed.
- City names were standardized to seven cities.
- Auto-renew values were standardized to Yes and No.
- Ages outside 10-100 were converted to missing values.
- Missing ages and payment modes were not imputed.

Imputation is deferred to the training pipeline in
Part B to prevent data leakage.

### A4. Recharge Cleaning

- Removed 60 duplicate records.
- Removed 10 orphan recharge records.
- Standardized 5099 recharge status values.
- Rebuilt 364 invalid amounts using the subscriber's
  monthly recharge amount.
- Parsed 12985 recharge dates.
- Copied the plans dataset without modification.

The cleaned datasets were saved in data/clean/.

### A5. SQLite Database and SQL Queries

Three tables were created in data/tataplay.db:
subscribers, recharges and plans.

Q1: Revenue by subscription plan was calculated using
INNER JOIN, GROUP BY, SUM, AVG and COUNT.

Premium plan revenue was cross-checked using
a pandas groupby.

Q2: Subscribers without successful recharges were
identified using LEFT JOIN.

An INNER JOIN would exclude subscribers who have
no matching successful recharge. Therefore, it would
silently hide these subscribers from the result.

Q3: RANK, DENSE_RANK and ROW_NUMBER were used to
compare subscriber spending within each city.

RANK is appropriate for identifying all tied top
spenders. DENSE_RANK also identifies the same top
spenders but differs in subsequent ranks, whereas
ROW_NUMBER selects only one subscriber as first.

Q4: A window function calculated the running total
of successful recharges for subscriber TP00010.

### Actual Execution Results

```text

--- DATASET SHAPES ---
Subscribers: (2415, 17)
Recharges: (13055, 6)
Plans: (6, 5)

--- SUBSCRIBERS AUDIT ---
                        Data Type  Missing Count  Missing Percentage
subscriber_id                 str              0                0.00
city                          str              0                0.00
plan_id                       str              0                0.00
tenure_months               int64              0                0.00
age                       float64             99                4.10
payment_mode                  str            116                4.80
auto_renew                    str              0                0.00
add_on_count                int64              0                0.00
monthly_recharge_inr        int64              0                0.00
hours_watched_per_week    float64              0                0.00
hd_hours_per_week         float64              0                0.00
sports_hours_per_week     float64              0                0.00
channels_watched            int64              0                0.00
support_calls_90d           int64              0                0.00
closure_request_logged        str              0                0.00
next_cycle_recharge_inr   float64            516               21.37
churned                     int64              0                0.00

Duplicate rows: 15

--- RECHARGES AUDIT ---
              Data Type  Missing Count  Missing Percentage
recharge_id         str              0                 0.0
subscriber_id       str              0                 0.0
recharge_date       str              0                 0.0
amount_inr          str              0                 0.0
status              str              0                 0.0
channel             str              0                 0.0

Duplicate rows: 60

--- DETAILED SUBSCRIBER AUDIT ---
Distinct subscribers: 2400
Invalid ages: 6
Distinct city spellings: 22
Distinct auto-renew spellings: 6

--- DETAILED RECHARGE AUDIT ---
Distinct recharge IDs: 12995
Non-numeric amounts: 366
Distinct status spellings: 6
Orphan recharge rows: 10

City values corrected: 892
Auto-renew values corrected: 695
Invalid ages corrected: 6

--- CLEAN SUBSCRIBERS ---
Total subscribers: 2400

City distribution:
city
Mumbai       524
Delhi        436
Chennai      391
Bengaluru    386
Hyderabad    262
Pune         245
Kolkata      156
Name: count, dtype: int64

Auto-renew distribution:
auto_renew
No     1355
Yes    1045
Name: count, dtype: int64

Missing age: 104
Missing payment mode: 114
Churned subscribers: 514
Churn rate: 21.42

Clean subscriber file saved successfully.

--- CLEAN RECHARGES ---
Duplicates removed: 60
Orphan rows removed: 10
Status values corrected: 5099
Amounts rebuilt: 364
Dates parsed: 12985
Total clean recharges: 12985

Status distribution:
status
success    11442
failed      1422
pending      121
Name: count, dtype: int64

Total successful recharge amount: 6457573.0

All three clean CSV files saved successfully.

--- SQLITE DATABASE ---
subscribers : 2400 rows
recharges : 12985 rows
plans : 6 rows

SQLite database created successfully.

--- Q1: REVENUE BY PLAN ---
   plan_name  total_revenue  average_recharge  subscriber_count
     Premium      1471199.0            860.35               339
    Standard      1323622.0            492.60               559
 Standard HD      1283471.0            645.61               407
Premium Plus      1262398.0           1075.30               228
       Basic       782554.0            326.61               493
  Basic Lite       334329.0            224.83               298

Pandas Premium revenue: 1471199.0

--- Q2: NO SUCCESSFUL RECHARGE ---
Total subscribers: 76
Zero tenure subscribers: 68

--- Q3: CITY RANKINGS ---

Rank 1 per city:
city
Bengaluru    10
Chennai      10
Delhi         5
Hyderabad     5
Kolkata       2
Mumbai        6
Pune          4
dtype: int64

Row number 1 per city:
city
Bengaluru    1
Chennai      1
Delhi        1
Hyderabad    1
Kolkata      1
Mumbai       1
Pune         1
dtype: int64

Kolkata first four rows:
   city subscriber_id  total  rank_value  dense_rank_value  row_number_value
Kolkata       TP00074 6876.0           1                 1                 1
Kolkata       TP00917 6876.0           1                 1                 2
Kolkata       TP00143 6582.0           3                 2                 3
Kolkata       TP01355 6582.0           3                 2                 4

--- Q4: RUNNING TOTAL ---
recharge_id       recharge_date  amount_inr  running_total
    R000053 2025-10-15 00:00:00       498.0          498.0
    R000055 2025-12-15 00:00:00       498.0          996.0
    R000056 2026-01-15 00:00:00       498.0         1494.0
    R000057 2026-02-15 00:00:00       498.0         1992.0
    R000058 2026-03-13 00:00:00       498.0         2490.0
Total rows: 5
Final running total: 2490.0

ALL FOUR SQL QUERIES COMPLETED.
```
```text

--- DATASET SHAPES ---
Subscribers: (2415, 17)
Recharges: (13055, 6)
Plans: (6, 5)

--- SUBSCRIBERS AUDIT ---
                        Data Type  Missing Count  Missing Percentage
subscriber_id                 str              0                0.00
city                          str              0                0.00
plan_id                       str              0                0.00
tenure_months               int64              0                0.00
age                       float64             99                4.10
payment_mode                  str            116                4.80
auto_renew                    str              0                0.00
add_on_count                int64              0                0.00
monthly_recharge_inr        int64              0                0.00
hours_watched_per_week    float64              0                0.00
hd_hours_per_week         float64              0                0.00
sports_hours_per_week     float64              0                0.00
channels_watched            int64              0                0.00
support_calls_90d           int64              0                0.00
closure_request_logged        str              0                0.00
next_cycle_recharge_inr   float64            516               21.37
churned                     int64              0                0.00

Duplicate rows: 15

--- RECHARGES AUDIT ---
              Data Type  Missing Count  Missing Percentage
recharge_id         str              0                 0.0
subscriber_id       str              0                 0.0
recharge_date       str              0                 0.0
amount_inr          str              0                 0.0
status              str              0                 0.0
channel             str              0                 0.0

Duplicate rows: 60

--- DETAILED SUBSCRIBER AUDIT ---
Distinct subscribers: 2400
Invalid ages: 6
Distinct city spellings: 22
Distinct auto-renew spellings: 6

--- DETAILED RECHARGE AUDIT ---
Distinct recharge IDs: 12995
Non-numeric amounts: 366
Distinct status spellings: 6
Orphan recharge rows: 10

City values corrected: 892
Auto-renew values corrected: 695
Invalid ages corrected: 6

--- CLEAN SUBSCRIBERS ---
Total subscribers: 2400

City distribution:
city
Mumbai       524
Delhi        436
Chennai      391
Bengaluru    386
Hyderabad    262
Pune         245
Kolkata      156
Name: count, dtype: int64

Auto-renew distribution:
auto_renew
No     1355
Yes    1045
Name: count, dtype: int64

Missing age: 104
Missing payment mode: 114
Churned subscribers: 514
Churn rate: 21.42

Clean subscriber file saved successfully.

--- CLEAN RECHARGES ---
Duplicates removed: 60
Orphan rows removed: 10
Status values corrected: 5099
Amounts rebuilt: 364
Dates parsed: 12985
Total clean recharges: 12985

Status distribution:
status
success    11442
failed      1422
pending      121
Name: count, dtype: int64

Total successful recharge amount: 6457573.0

All three clean CSV files saved successfully.

--- SQLITE DATABASE ---
subscribers : 2400 rows
recharges : 12985 rows
plans : 6 rows

SQLite database created successfully.

--- Q1: REVENUE BY PLAN ---
   plan_name  total_revenue  average_recharge  subscriber_count
     Premium      1471199.0            860.35               339
    Standard      1323622.0            492.60               559
 Standard HD      1283471.0            645.61               407
Premium Plus      1262398.0           1075.30               228
       Basic       782554.0            326.61               493
  Basic Lite       334329.0            224.83               298

Pandas Premium revenue: 1471199.0

--- Q2: NO SUCCESSFUL RECHARGE ---
Total subscribers: 76
Zero tenure subscribers: 68

--- Q3: CITY RANKINGS ---

Rank 1 per city:
city
Bengaluru    10
Chennai      10
Delhi         5
Hyderabad     5
Kolkata       2
Mumbai        6
Pune          4
dtype: int64

Row number 1 per city:
city
Bengaluru    1
Chennai      1
Delhi        1
Hyderabad    1
Kolkata      1
Mumbai       1
Pune         1
dtype: int64

Kolkata first four rows:
   city subscriber_id  total  rank_value  dense_rank_value  row_number_value
Kolkata       TP00074 6876.0           1                 1                 1
Kolkata       TP00917 6876.0           1                 1                 2
Kolkata       TP00143 6582.0           3                 2                 3
Kolkata       TP01355 6582.0           3                 2                 4

--- Q4: RUNNING TOTAL ---
recharge_id       recharge_date  amount_inr  running_total
    R000053 2025-10-15 00:00:00       498.0          498.0
    R000055 2025-12-15 00:00:00       498.0          996.0
    R000056 2026-01-15 00:00:00       498.0         1494.0
    R000057 2026-02-15 00:00:00       498.0         1992.0
    R000058 2026-03-13 00:00:00       498.0         2490.0
Total rows: 5
Final running total: 2490.0

ALL FOUR SQL QUERIES COMPLETED.
```



## Part B

### B1. Problem Framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Identify subscribers likely to churn and prioritize retention interventions. |
| Who acts on the prediction? | The retention desk contacts high-risk subscribers and offers appropriate retention incentives. |
| What is the target column? | churned |
| What type of target is it? | Binary categorical target: 0 = retained, 1 = churned. This is supervised binary classification. |
| What does a wrong prediction cost? | False negative: INR 1200 in lost revenue. False positive: INR 300 for an unnecessary retention offer. |

### Class Balance

| Class | Count | Percentage |
|---|---:|---:|
| Retained (0) | 1886 | 78.58% |
| Churned (1) | 514 | 21.42% |
| Total | 2400 | 100% |

### Business Objective

The objective is to minimize the financial cost of
incorrect churn predictions rather than simply
maximize classification accuracy.

Missing a churner costs four times as much as
making an unnecessary retention offer.




### B2. Feature Engineering and Data Leakage

Three additional features were constructed:

- n_success_6m: Successful recharges.
- n_failed_6m: Failed recharges.
- recency_days: Days since last successful recharge.

The observation window ends on 2026-03-31.

The dataset was split using stratified sampling
with random_state=42.

Training data was used to learn model parameters,
validation data to select models and thresholds,
and test data only for final evaluation.

The leakage experiment demonstrated that including
closure_request_logged and next_cycle_recharge_inr
artificially inflated predictive performance.

These variables are unavailable at prediction time,
so the leaky model cannot be used in production.

### B3. Preprocessing

Numerical features were processed using median
imputation and StandardScaler.

Categorical features were processed using
most-frequent imputation and OneHotEncoder.

All preprocessing was fitted on training data only.
The training mean differs from the full-data mean
because the training set is a subset of the data.

### B4. Baseline Models and Overfitting

The following models were evaluated:

- Majority-class baseline
- Logistic Regression
- Decision Tree
- Random Forest

Decision tree depths from 1 to 10 were evaluated.

The widening gap between training performance
and validation performance indicates overfitting.
Greedy decision trees can learn increasingly
specific patterns and noise in the training data.

### B5. Hyperparameter Tuning

Stratified five-fold cross-validation was performed
using GridSearchCV with F1 scoring.

Logistic Regression was evaluated over 5 parameter
combinations, requiring 25 cross-validation fits.

Random Forest was evaluated over 45 combinations,
requiring 225 cross-validation fits.

Logistic Regression was more consistent across
folds because its observed standard deviation
was lower (0.035 versus 0.061).

### B6. Threshold Optimization

Thresholds from 0.10 to 0.90 were evaluated
in increments of 0.05 on validation data.

Financial cost was calculated as:

Cost = 1200 * FN + 300 * FP

The final model and threshold were selected
using the lowest validation cost.

Both models were subsequently evaluated on
the held-out test dataset.

### B7. Model Interpretation and Persistence

Random Forest feature importance was calculated
using feature_importances_.

Logistic Regression coefficients were examined:

- Support calls: Frequent complaints may indicate
  subscriber dissatisfaction.
- Tenure: Longer relationships may indicate loyalty.
- Failed recharges: Payment difficulties may
  increase the likelihood of cancellation.

Feature importance indicates predictive relevance,
not necessarily a causal relationship.

The selected pipeline was saved using Joblib.

The following output files were generated:

- outputs/churn_model.joblib
- outputs/model_metadata.json
- outputs/test_scores.csv

No imputer, scaler, encoder or threshold search
was fitted using test data.

Order of operations:

Training -> Cross-validation -> Validation threshold
selection -> Final test evaluation -> Model saving.

### Actual Execution Results


```text

--- B2: FEATURE ENGINEERING ---
Total subscribers: 2400
Numeric features: 12
Categorical features: 4
Total input features: 16
Missing recency values: 76

Sample engineered features:
subscriber_id  n_success_6m  n_failed_6m  recency_days
      TP01119             6            0          26.0
      TP01122             1            0          15.0
      TP01077             3            3           8.0
      TP00183             6            0          26.0
      TP01992             5            1           3.0

--- B2.2: DATA SPLITTING ---
Training | Rows: 1440 | Churners: 308 | Churn rate: 21.39
Validation | Rows: 480 | Churners: 103 | Churn rate: 21.46
Testing | Rows: 480 | Churners: 103 | Churn rate: 21.46

No subscriber overlap between datasets.
DATA SPLITTING COMPLETED.

--- B2.3: DATA LEAKAGE EXPERIMENT ---
          Model  Accuracy  F1 Score
   With leakage     0.983     0.961
Without leakage     0.823     0.514

Leakage variables excluded from final features.
DATA LEAKAGE EXPERIMENT COMPLETED.

--- B3: PREPROCESSING ---
Original features: 16
Transformed features: 31
Learned median age: 38.0
Training mean tenure: 22.65
Full dataset mean tenure: 22.46
Training missing values: 0
Validation missing values: 0

PREPROCESSING VERIFICATION COMPLETED.

--- B4: BASELINE MODELS ---

Majority-class baseline:
Accuracy: 0.785
F1: 0.0

Logistic Regression:
Accuracy: 0.833
Precision: 0.646
Recall: 0.495
F1: 0.56

Decision Tree:
Training accuracy: 1.0
Validation F1: 0.459

Random Forest:
Training accuracy: 1.0
Validation F1: 0.514

--- DECISION TREE DEPTH EXPERIMENT ---
 Depth  Training Accuracy  Validation F1
     1              0.815          0.434
     2              0.832          0.413
     3              0.839          0.408
     4              0.844          0.422
     5              0.862          0.529
     6              0.883          0.545
     7              0.908          0.488
     8              0.924          0.489
     9              0.944          0.468
    10              0.957          0.440

Best decision tree depth: 6
BASELINE MODELS COMPLETED.

--- B5: HYPERPARAMETER TUNING ---

Tuning Logistic Regression...
Fitting 5 folds for each of 5 candidates, totalling 25 fits

Best Logistic Regression parameters:
{'model__C': 100}
Best mean CV F1: 0.507
CV standard deviation: 0.035
Combinations: 5
CV fits: 25

Tuning Random Forest...
Fitting 5 folds for each of 45 candidates, totalling 225 fits

Best Random Forest parameters:
{'model__max_depth': 8, 'model__max_features': 5, 'model__n_estimators': 100}
Best mean CV F1: 0.439
CV standard deviation: 0.061
Combinations: 45
CV fits: 225

--- CROSS-VALIDATION COMPARISON ---
              Model  Mean CV F1  Standard Deviation
Logistic Regression       0.507               0.035
      Random Forest       0.439               0.061

HYPERPARAMETER TUNING COMPLETED.

--- B6: THRESHOLD OPTIMIZATION ---

--- Logistic Regression: VALIDATION THRESHOLDS ---
 Threshold  TN  FP  FN  TP  Precision  Recall    F1   Cost
      0.10 199 178  10  93      0.343   0.903 0.497  65400
      0.15 241 136  17  86      0.387   0.835 0.529  61200
      0.20 265 112  19  84      0.429   0.816 0.562  56400
      0.25 287  90  28  75      0.455   0.728 0.560  60600
      0.30 300  77  32  71      0.480   0.689 0.566  61500
      0.35 313  64  36  67      0.511   0.650 0.573  62400
      0.40 328  49  41  62      0.559   0.602 0.579  63900
      0.45 339  38  46  57      0.600   0.553 0.576  66600
      0.50 348  29  53  50      0.633   0.485 0.549  72300
      0.55 354  23  57  46      0.667   0.447 0.535  75300
      0.60 360  17  62  41      0.707   0.398 0.509  79500
      0.65 365  12  64  39      0.765   0.379 0.506  80400
      0.70 367  10  69  34      0.773   0.330 0.463  85800
      0.75 370   7  72  31      0.816   0.301 0.440  88500
      0.80 375   2  76  27      0.931   0.262 0.409  91800
      0.85 377   0  82  21      1.000   0.204 0.339  98400
      0.90 377   0  91  12      1.000   0.117 0.209 109200

Best threshold: 0.2
Minimum validation cost: 56400

--- Random Forest: VALIDATION THRESHOLDS ---
 Threshold  TN  FP  FN  TP  Precision  Recall    F1   Cost
      0.10 141 236   5  98      0.293   0.951 0.449  76800
      0.15 209 168  11  92      0.354   0.893 0.507  63600
      0.20 251 126  15  88      0.411   0.854 0.555  55800
      0.25 284  93  22  81      0.466   0.786 0.585  54300
      0.30 308  69  27  76      0.524   0.738 0.613  53100
      0.35 325  52  36  67      0.563   0.650 0.604  58800
      0.40 339  38  39  64      0.627   0.621 0.624  58200
      0.45 349  28  48  55      0.663   0.534 0.591  66000
      0.50 361  16  59  44      0.733   0.427 0.540  75600
      0.55 366  11  72  31      0.738   0.301 0.428  89700
      0.60 374   3  83  20      0.870   0.194 0.317 100500
      0.65 376   1  89  14      0.933   0.136 0.237 107100
      0.70 377   0  91  12      1.000   0.117 0.209 109200
      0.75 377   0  99   4      1.000   0.039 0.075 118800
      0.80 377   0 102   1      1.000   0.010 0.019 122400
      0.85 377   0 102   1      1.000   0.010 0.019 122400
      0.90 377   0 103   0      0.000   0.000 0.000 123600

Best threshold: 0.3
Minimum validation cost: 53100

--- FINAL MODEL SELECTION ---
Selected model: Random Forest
Selected threshold: 0.3
Selection based on validation cost: 53100

--- FINAL TEST SET RESULTS ---
 Threshold  TN  FP  FN  TP  Precision  Recall    F1  Cost               Model
       0.2 275 102  17  86      0.457   0.835 0.591 51000 Logistic Regression
       0.3 310  67  29  74      0.525   0.718 0.607 54900       Random Forest

--- BUSINESS COST COMPARISON ---
No action cost: 123600
Offer everybody cost: 113100
Selected model cost: 54900
Money saved: 68700
Percentage cost reduction: 55.58

--- ACCEPTANCE CRITERIA ---
Cost <= 60% of no action: True
Recall >= 0.55: True
F1 >= 0.50: True

THRESHOLD OPTIMIZATION COMPLETED.

--- B6: THRESHOLD OPTIMIZATION ---

--- Logistic Regression: VALIDATION THRESHOLDS ---
 Threshold  TN  FP  FN  TP  Precision  Recall    F1   Cost
      0.10 199 178  10  93      0.343   0.903 0.497  65400
      0.15 241 136  17  86      0.387   0.835 0.529  61200
      0.20 265 112  19  84      0.429   0.816 0.562  56400
      0.25 287  90  28  75      0.455   0.728 0.560  60600
      0.30 300  77  32  71      0.480   0.689 0.566  61500
      0.35 313  64  36  67      0.511   0.650 0.573  62400
      0.40 328  49  41  62      0.559   0.602 0.579  63900
      0.45 339  38  46  57      0.600   0.553 0.576  66600
      0.50 348  29  53  50      0.633   0.485 0.549  72300
      0.55 354  23  57  46      0.667   0.447 0.535  75300
      0.60 360  17  62  41      0.707   0.398 0.509  79500
      0.65 365  12  64  39      0.765   0.379 0.506  80400
      0.70 367  10  69  34      0.773   0.330 0.463  85800
      0.75 370   7  72  31      0.816   0.301 0.440  88500
      0.80 375   2  76  27      0.931   0.262 0.409  91800
      0.85 377   0  82  21      1.000   0.204 0.339  98400
      0.90 377   0  91  12      1.000   0.117 0.209 109200

Best threshold: 0.2
Minimum validation cost: 56400

--- Random Forest: VALIDATION THRESHOLDS ---
 Threshold  TN  FP  FN  TP  Precision  Recall    F1   Cost
      0.10 141 236   5  98      0.293   0.951 0.449  76800
      0.15 209 168  11  92      0.354   0.893 0.507  63600
      0.20 251 126  15  88      0.411   0.854 0.555  55800
      0.25 284  93  22  81      0.466   0.786 0.585  54300
      0.30 308  69  27  76      0.524   0.738 0.613  53100
      0.35 325  52  36  67      0.563   0.650 0.604  58800
      0.40 339  38  39  64      0.627   0.621 0.624  58200
      0.45 349  28  48  55      0.663   0.534 0.591  66000
      0.50 361  16  59  44      0.733   0.427 0.540  75600
      0.55 366  11  72  31      0.738   0.301 0.428  89700
      0.60 374   3  83  20      0.870   0.194 0.317 100500
      0.65 376   1  89  14      0.933   0.136 0.237 107100
      0.70 377   0  91  12      1.000   0.117 0.209 109200
      0.75 377   0  99   4      1.000   0.039 0.075 118800
      0.80 377   0 102   1      1.000   0.010 0.019 122400
      0.85 377   0 102   1      1.000   0.010 0.019 122400
      0.90 377   0 103   0      0.000   0.000 0.000 123600

Best threshold: 0.3
Minimum validation cost: 53100

--- FINAL MODEL SELECTION ---
Selected model: Random Forest
Selected threshold: 0.3
Selection based on validation cost: 53100

--- FINAL TEST SET RESULTS ---
 Threshold  TN  FP  FN  TP  Precision  Recall    F1  Cost               Model
       0.2 275 102  17  86      0.457   0.835 0.591 51000 Logistic Regression
       0.3 310  67  29  74      0.525   0.718 0.607 54900       Random Forest

--- BUSINESS COST COMPARISON ---
No action cost: 123600
Offer everybody cost: 113100
Selected model cost: 54900
Money saved: 68700
Percentage cost reduction: 55.58

--- ACCEPTANCE CRITERIA ---
Cost <= 60% of no action: True
Recall >= 0.55: True
F1 >= 0.50: True

THRESHOLD OPTIMIZATION COMPLETED.

--- B7: FEATURE IMPORTANCE ---

Top 5 Random Forest features:
               Feature  Importance
num__support_calls_90d      0.1961
     num__recency_days      0.0906
    num__tenure_months      0.0818
     num__n_success_6m      0.0786
num__hd_hours_per_week      0.0668

Selected Logistic Regression coefficients:
               Feature  Coefficient
    num__tenure_months      -0.5112
num__support_calls_90d       1.0747
      num__n_failed_6m       0.2111

Selected model: Random Forest
Selected threshold: 0.3
Model saved successfully.
Reloaded probabilities match: True
Reloaded predictions match: True

Test scores exported successfully.
Test score rows: 480

Sample test scores:
subscriber_id  churn_probability  churned
      TP02319           0.053717        0
      TP00393           0.121005        0
      TP01980           0.137223        0
      TP00432           0.080790        0
      TP01395           0.227682        0
      TP00196           0.365573        0
      TP02306           0.165143        0
      TP01612           0.071478        0
      TP00532           0.826125        1
      TP00826           0.310618        1

PART B COMPLETED SUCCESSFULLY.
```



## Part C

### C1. K-Means Clustering

Customer segmentation was performed using:

- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

All three features were standardized using
StandardScaler.

K-means clustering was evaluated for K values
from 2 to 8, using n_init=10 and random_state=42.

Inertia decreases as the number of clusters
increases because customers can be represented
by more centroids.

K=2 has the highest reference silhouette score
because it captures the broadest separation
between customers.

However, neither minimum inertia nor maximum
silhouette alone determines the most useful
business segmentation.

K=4 was selected as a compromise between
diminishing inertia, reasonable silhouette
performance and business interpretability.

### C2. Customer Profiling

Four customer segments were identified:

| Segment | Recommended Action |
|---|---|
| Premium | Personalized loyalty benefits |
| At-Risk | Prioritize retention interventions |
| Budget | Recommend affordable plans |
| Established | Encourage relevant upgrades |

The Premium segment was identified using the
highest mean monthly recharge.

The At-Risk segment was identified using the
highest observed churn rate.

Churn labels were used only for describing the
clusters, not for training K-means.

Cluster IDs are arbitrary labels and do not
represent an ordered ranking.

A new subscriber with four months of tenure,
15 weekly viewing hours and INR 520 monthly
recharge was assigned manually using standardized
features and Euclidean distances to all centroids.

The manual assignment was checked against
KMeans.predict.

### C3. Correlation and Regression

Correlation analysis was performed to identify
multicollinearity among viewing-related features.

Three regression models were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression

Only retained subscribers were used to train
the next-cycle recharge prediction models.

Ridge and Lasso hyperparameters were optimized
using five-fold cross-validation and R2 scoring.

Performance was evaluated using R2, MAE and RMSE.

Lasso can remove redundant features by shrinking
their coefficients to exactly zero. Correlated
features provide overlapping information, so
some can be removed without substantially
reducing predictive performance.

A coefficient stability experiment was conducted
using five random 80% training subsamples.

Population standard deviation (ddof=0) was used.

Ridge regularization can stabilize coefficients
when predictors are highly correlated. Individual
coefficients from unregularized regression should
therefore be interpreted cautiously.

### C4. Revenue at Risk

The churn probabilities from Part B were combined
with next-cycle recharge predictions from the
best Ridge model.

Revenue at risk was calculated as:

Revenue at risk = churn probability *
predicted next-cycle recharge.

The 15 subscribers with the highest expected
revenue at risk were selected for prioritized
retention interventions.

The following output files were generated:

- outputs/segments.csv
- outputs/retention_priority.csv

The priority list uses test subscribers whose
outcomes are already known. It illustrates the
method and is not a forward-looking evaluation.

### Actual Execution Results

```text

--- C1: K-MEANS CLUSTERING ---
Subscribers: 2400
Clustering features: 3

--- CLUSTER EVALUATION ---
 K  Inertia  Silhouette
 2 3728.219       0.420
 3 2812.958       0.346
 4 2193.933       0.340
 5 1781.092       0.343
 6 1502.476       0.344
 7 1292.830       0.364
 8 1191.417       0.336

Selected K: 4
K-MEANS CLUSTERING COMPLETED.

--- C2: CUSTOMER PROFILING ---

--- SEGMENT PROFILES ---
            Size  Mean_Tenure  Mean_Hours  Mean_Recharge  Churn_Rate Segment_Name                  Recommended_Action
segment_id                                                                                                           
0            593        23.58        7.08         301.33       22.43       Budget          Recommend affordable plans
1            543        34.16       22.24         559.73       13.44  Established         Encourage relevant upgrades
2            480        34.20       33.64         942.32       10.62      Premium       Personalized loyalty benefits
3            784         6.32       14.85         513.51       32.78      At-Risk  Prioritize retention interventions

--- NEW SUBSCRIBER ASSIGNMENT ---
Scaler means: [ 22.46        18.35920833 557.30125   ]
Scaler standard deviations: [ 15.30335148  10.41354319 261.0459404 ]
Original values: [  4  15 520]
Standardised values: [-1.2063 -0.3226 -0.1429]
Cluster: 0 | Segment: Budget | Centroid: [ 0.0734 -1.0834 -0.9806] | Distance: 1.7083
Cluster: 1 | Segment: Established | Centroid: [0.7629 0.3727 0.0075] | Distance: 2.0937
Cluster: 2 | Segment: Premium | Centroid: [0.7673 1.4673 1.4749] | Distance: 3.117
Cluster: 3 | Segment: At-Risk | Centroid: [-1.056  -0.3379 -0.1667] | Distance: 0.1529

Manual cluster: 3
Predicted cluster: 3
Assigned segment: At-Risk
Nearest distance: 0.1529
Manual assignment matches prediction: True

Segments exported: 2400
CUSTOMER PROFILING COMPLETED.

--- C3: CORRELATION ANALYSIS ---
                        hours_watched_per_week  hd_hours_per_week  sports_hours_per_week  channels_watched
hours_watched_per_week                   1.000              0.979                  0.947             0.938
hd_hours_per_week                        0.979              1.000                  0.927             0.921
sports_hours_per_week                    0.947              0.927                  1.000             0.891
channels_watched                         0.938              0.921                  0.891             1.000

Highly correlated feature pairs:
hours_watched_per_week <-> hd_hours_per_week : 0.979
hours_watched_per_week <-> sports_hours_per_week : 0.947
hours_watched_per_week <-> channels_watched : 0.938
hd_hours_per_week <-> sports_hours_per_week : 0.927
hd_hours_per_week <-> channels_watched : 0.921

--- REGRESSION DATA SPLIT ---
Retained subscribers: 1886
Training rows: 1508
Testing rows: 378

Best Ridge alpha: 0.01
Best Lasso alpha: 0.1

--- REGRESSION MODEL COMPARISON ---
            Model  Alpha  CV R2  Test R2     MAE    RMSE
Linear Regression    NaN 0.9941    0.993 20.1567 24.7015
            Ridge   0.01 0.9941    0.993 20.1564 24.7010
            Lasso   0.10 0.9941    0.993 20.1135 24.6488

--- LASSO COEFFICIENTS ---
               Feature  Coefficient
  monthly_recharge_inr    269.59999
         tenure_months      0.00000
hours_watched_per_week     -0.00000
     hd_hours_per_week     30.98026
 sports_hours_per_week     23.86719
      channels_watched      0.00000
     support_calls_90d     -0.93093

Features removed by Lasso:
['tenure_months', 'hours_watched_per_week', 'channels_watched']

--- COEFFICIENT STABILITY ---
 Sample  Linear Coefficient  Ridge Coefficient
      1             -5.7315            13.2598
      2             -1.7122            15.5537
      3             -4.8386            13.5812
      4             -7.7364            13.0237
      5             -4.7335            13.7861

Linear Regression coefficient SD: 1.9451
Ridge coefficient SD: 0.8955
Ridge improves stability: True

REGRESSION ANALYSIS COMPLETED.

--- C4: REVENUE AT RISK ---
Test subscribers: 480

--- TOP 15 PRIORITY SUBSCRIBERS ---
subscriber_id  churn_probability  predicted_next_recharge_inr  revenue_at_risk_inr segment_name  churned
      TP00798             0.8176                     973.5548             795.9951      Premium        1
      TP02346             0.7270                    1012.0645             735.7946      Premium        1
      TP02228             0.5828                    1194.0957             695.8871      Premium        1
      TP00923             0.5319                    1298.7585             690.8124      Premium        1
      TP00986             0.7046                     908.6574             640.1950      At-Risk        1
      TP00453             0.5758                    1037.0718             597.1519      At-Risk        1
      TP00061             0.6887                     866.3872             596.6685      At-Risk        1
      TP01620             0.6533                     893.3945             583.6329      At-Risk        1
      TP00188             0.6572                     784.0902             515.3252  Established        1
      TP02317             0.4429                    1116.0448             494.2714      Premium        1
      TP01548             0.3662                    1320.7460             483.7138      Premium        0
      TP01015             0.4021                    1195.1264             480.6040      Premium        0
      TP00834             0.6513                     726.8224             473.3720      At-Risk        1
      TP00447             0.4435                    1059.2481             469.7611      At-Risk        0
      TP02113             0.7454                     621.5925             463.3457  Established        1

Total revenue at risk: 8716.53
Actual churners among top 15: 12
Churn rate among top 15: 80.0
Overall churn rate: 21.42

--- ACCEPTANCE CRITERIA ---
15 priority subscribers: True
At least 9 actual churners: True

Retention priority file saved.
PART C COMPLETED SUCCESSFULLY.
```


## Part D

### D1. Reliable LLM API Client

The LLM client was implemented in llm_client.py
using the supplied offline mock API.

The client implements:

- Bearer authentication.
- OpenRouter-compatible request payload.
- Model: openai/gpt-4o-mini.
- Default temperature: 0.0.
- Default maximum output tokens: 300.
- HTTP status code handling.
- A maximum of three retries for HTTP 429.
- Exponential backoff: 0.05, 0.10 and 0.20 seconds.
- Truncated response detection.
- Explicit conversation history.

HTTP 400, 401 and 404 errors are not retried.

The default execution mode is offline.

For optional live execution, set the environment
variable LLM_MODE=live and provide the API key
through OPENROUTER_API_KEY.

No real API credentials are stored in the repository.
Live execution is not required for reproduction.

### D2. Prompt Engineering

Three prompting strategies were evaluated:

- Weak prompting.
- Strong zero-shot prompting.
- Few-shot prompting with 13 examples.

The classifier was implemented using
ChatPromptTemplate, a custom LLM invocation
function and StrOutputParser.

Few-shot prompting improves classification by
providing examples of the desired output.

The remaining mixed-intent errors can be addressed
by adding examples that distinguish the primary
customer request from secondary complaints.
Ambiguous cases can be routed for human review.

Chain-of-thought prompting may be useful for
complex multi-step reasoning tasks where additional
reasoning improves accuracy. It is unnecessary
for this constrained four-label classification
task because it increases token usage without
requiring additional reasoning in the output.

### D3. Structured Extraction and Validation

Pydantic was used to validate:

- Subscriber ID: optional string.
- Category: one of five permitted categories.
- Urgency: integer between 1 and 5.
- Wants refund: boolean.

Invalid responses were retried a maximum of
two times using validation feedback.

Records that remained invalid were assigned
manual_review status without stopping the run.

In production, these records would be forwarded
to a human support agent for correction or
clarification.

### D4. Retrieval-Augmented Generation

Five policy documents were processed using
overlapping character-based chunks.

Embedding model: all-MiniLM-L6-v2 using
SentenceTransformerEmbeddingFunction.

Vector database: ChromaDB.

Distance metric: cosine distance.

Similarity = 1 - cosine distance.

The standard chunk configuration was:

- Chunk size: 400 characters.
- Overlap: 60 characters.
- Retrieval: top three chunks.

Semantic retrieval identifies related meanings
even when questions use different terminology
from the original policy documents.
Keyword matching depends more heavily on
shared words and therefore misses paraphrases.

A rejection threshold was calibrated from
the observed answerable and unanswerable
similarity scores.

The limited separation margin means that
borderline questions may be misclassified
if the embedding model or documents change.

Grounded responses were compared against
ungrounded mock LLM responses.

A smaller chunk configuration of 200 characters
with 30 characters of overlap was also evaluated.

Smaller chunks can separate policy conditions
from their associated benefits. They can also
truncate sentences, reducing the information
available for answer generation.

### D5. Integrated Retention Copilot

The retention copilot integrates:

- SQLite subscriber database from Part A.
- Saved churn prediction pipeline from Part B.
- Customer segments and revenue-at-risk ranking
  from Part C.
- Policy retrieval and structured validation
  from Part D.

Subscriber probabilities were recalculated using
the shared feature-engineering function.

Saved and recalculated probabilities were
compared to four decimal places.

Subscribers without successful recharges retain
missing recency values for numerical imputation.

Risk bands:

| Probability | Risk band |
|---|---|
| >= 0.40 | High |
| >= 0.20 and < 0.40 | Medium |
| < 0.20 | Low |

Retention rules:

| Risk band | Condition | Recommended action |
|---|---|---|
| High | At least 3 failed recharges | Auto-renew setup call and 7-day grace extension |
| High | Fewer than 3 failures and tenure >= 12 months | 15% discount on next three recharges |
| High | Fewer than 3 failures and tenure < 12 months | Free add-on pack for two months |
| Medium or Low | Any tenure | No retention offer |

Every valid recommendation must comply with
retention_offers_policy.txt.

Generated responses were validated using
Pydantic and additional consistency checks.

### Part D Output Files

- outputs/ticket_classification.csv
- outputs/ticket_extractions.jsonl
- outputs/rag_eval.csv
- outputs/retention_briefs.jsonl

### Actual Execution Results

#### D1 - Execution Results

```text
No Authorization: 401

Wrong URL: 404

max_tokens=3 finish_reason: length

Warning: finish_reason = length (truncated output)

Truncated text: I am

Without history: I do not know your name.

With history: Your name is Asha.

Successful requests: 30

Rate limits recovered: 3

Total calls to post: 33

D1 COMPLETED SUCCESSFULLY.
```

#### D2 - Execution Results

```text
--- D2: PROMPT ENGINEERING ---

Total tickets: 150

Readable tickets: 146

Few-shot examples: 13



Completed: weak

Valid labels: 0

Correct: 0

Accuracy: 0.0

Recovered rate limits: 18



Completed: zero_shot

Valid labels: 146

Correct: 123

Accuracy: 84.25

Recovered rate limits: 18



Completed: few_shot

Valid labels: 146

Correct: 142

Accuracy: 97.26

Recovered rate limits: 18



--- PROMPT COMPARISON ---

   Prompt  Valid labels  Correct  Accuracy (%)  Recovered 429

     weak             0        0          0.00             18

zero_shot           146      123         84.25             18

 few_shot           146      142         97.26             18



--- FEW-SHOT ERRORS ---

ticket_id                                                                                                  text true_category     few_shot

    T0041    Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.   plan_change      billing

    T0094                                  I want to cancel my subscription because the picture keeps freezing.  cancellation       signal

    T0110              Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.        signal cancellation

    T0136 Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.        signal cancellation



Remaining errors: 4



Error interpretation: Mixed-intent tickets contain competing customer support topics.

Proposed fix: Add examples that distinguish the primary requested action from secondary complaints. Route ambiguous tickets to human review when necessary.



Classification rows exported: 146



--- ACCEPTANCE CRITERIA ---

Weak valid labels = 0: True

Zero-shot correct = 123: True

Few-shot correct = 142: True

All runs recovered 18 rate limits: True



D2 EXECUTION COMPLETED.
```

#### D3 - Execution Results

```text
--- D3: PYDANTIC VALIDATION ---



String urgency converted: 3

Data type: int

Invalid field: ('urgency',) | Error type: less_than_equal

Invalid field: ('category',) | Error type: literal_error



--- PROCESSING TICKETS ---



--- EXTRACTION RESULTS ---

Total tickets: 150

Valid on first attempt: 118

Valid after one retry: 28

Valid after two retries: 0

Manual review: 4



--- FIRST-ATTEMPT FAILURES ---

Total: 32

Invalid JSON: 16

Chatty prose: 12

Unreadable: 4

Schema errors: 16

Invalid urgency: 6

Invalid category: 10



--- VALID RECORD ANALYSIS ---

Valid records: 146

Refund requests: 31

Null subscriber IDs: 75

Recovered rate limits: 23



--- MANUAL REVIEW TICKETS ---

T0018

T0059

T0104

T0141



--- ACCEPTANCE CRITERIA ---

118 first-attempt valid: True

28 valid after one retry: True

4 manual review: True

32 first-attempt failures: True

16 invalid JSON: True

16 schema errors: True

23 recovered rate limits: True

31 refund requests: True

75 null subscriber IDs: True



JSONL records exported: 150

D3 EXECUTION COMPLETED.
```

#### D4 - Execution Results

```text
--- D4: RAG POLICY ASSISTANT ---



Chunk size: 400 | Overlap: 60

cancellation_policy.txt | Chunks: 2

plan_change_policy.txt | Chunks: 3

recharge_and_refund_policy.txt | Chunks: 3

retention_offers_policy.txt | Chunks: 3

technical_support_policy.txt | Chunks: 2

Total chunks: 13



--- RETRIEVAL PERFORMANCE ---

Top-3 correct: 12

Top-1 correct: 12

Keyword baseline: 9



Answerable similarity range: 0.334 to 0.6366

Answerable mean similarity: 0.5135



Unanswerable questions:

                                             question  top1_similarity

                 Who won the cricket world cup final?           0.0694

           Give me a recipe for paneer butter masala.          -0.0466

           Does the company offer a student discount?           0.2954

Is international roaming available on the mobile app?           0.3037



Selected threshold: 0.3188

Separation margin: 0.0303

Closest unanswerable question: Is international roaming available on the mobile app?



--- GROUNDED ANSWERS ---

Correct grounded answers: 12

Correct refusals: 4

Unique ungrounded answers: 1

Example ungrounded answer: As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.

                                                                                  question      expected_fact                                                                                                                                                                                             grounded_answer  correct_fact

My top-up money was deducted but the recharge did not go through. When will I get it back?     5 working days                                                                               If the amount is debited but the recharge fails, the amount is returned to the original payment method within 5 working days.          True

                I paid cash at a shop and need my money returned. How long does that take?    10 working days Refunds for cash recharges made at retail partners are paid to the subscriber's bank account after verification, within 10 working\n\n \nscriber's bank account after verification, within 10 working days.          True

                   I topped up the wrong customer ID by mistake. Can the payment be moved?           24 hours                                               A recharge made on the wrong subscriber ID can be transferred to the correct ID only within 24 hours of the payment and only if the amount has not been used.          True

                                 What happens if my automatic payment does not go through?              twice                                                                                                  Auto-renew failures are retried automatically twice, 24 hours apart, before the subscription is suspended.          True

                                                Can I switch to a cheaper pack right away? next billing cycle                                                                                                       A downgrade takes effect from the next billing cycle and can be requested only once in every 90 days.          True

                                          How many extra channel packs can I keep at once?       maximum of 3                                                                                                                                                A subscriber can hold a maximum of 3 add-on packs at a time.          True

                    What does it cost to get an HD capable box if I am on a Standard plan?            INR 250                                         Moving from a standard definition plan to an HD plan needs an HD-capable set top box; the box swap is free for Premium plans and costs INR 250 for all other plans.          True

                    Which discount does a long-term subscriber who is likely to leave get?         15 percent                                                                     A High risk subscriber with a tenure of 12 months or more is eligible for a loyalty discount of 15 percent on the next three recharges.          True

                                              Can a customer take two offers back to back?           180 days                                                                                                                    A subscriber who accepted an offer in the last 180 days is not eligible for another one.          True

                My picture keeps breaking up and freezing. What will the company do first?            2 hours                                                                       Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, attempted within 2 hours of the call.          True

                                How soon does an engineer visit a Premium customer's home?           24 hours                                                                     If the problem continues, a technician visit is scheduled within 48 hours, or within 24 hours for Premium and Premium Plus subscribers.          True

           What is the fee for not sending the set top box back after closing the account?          INR 1,000                                                                                             The set top box must be returned within 15 days of closure, otherwise a non-return charge of INR 1,000 applies.          True

                                                      Who won the cricket world cup final?                                                                                                                                                                                I don't have enough information to answer that.         False

                                                Give me a recipe for paneer butter masala.                                                                                                                                                                                I don't have enough information to answer that.         False

                                                Does the company offer a student discount?                                                                                                                                                                                I don't have enough information to answer that.         False

                                     Is international roaming available on the mobile app?                                                                                                                                                                                I don't have enough information to answer that.         False



--- SMALLER CHUNK EXPERIMENT ---



Chunk size: 200 | Overlap: 30

cancellation_policy.txt | Chunks: 4

plan_change_policy.txt | Chunks: 5

recharge_and_refund_policy.txt | Chunks: 6

retention_offers_policy.txt | Chunks: 5

technical_support_policy.txt | Chunks: 5

Total chunks: 25

My top-up money was deducted but the recharge did not go through. When will I get it back? | Fact retrieved: True | Correct answer: True

I paid cash at a shop and need my money returned. How long does that take? | Fact retrieved: True | Correct answer: False

I topped up the wrong customer ID by mistake. Can the payment be moved? | Fact retrieved: True | Correct answer: True

What happens if my automatic payment does not go through? | Fact retrieved: False | Correct answer: False

Can I switch to a cheaper pack right away? | Fact retrieved: True | Correct answer: False

How many extra channel packs can I keep at once? | Fact retrieved: True | Correct answer: True

What does it cost to get an HD capable box if I am on a Standard plan? | Fact retrieved: True | Correct answer: True

Which discount does a long-term subscriber who is likely to leave get? | Fact retrieved: True | Correct answer: False

Can a customer take two offers back to back? | Fact retrieved: True | Correct answer: True

My picture keeps breaking up and freezing. What will the company do first? | Fact retrieved: True | Correct answer: True

How soon does an engineer visit a Premium customer's home? | Fact retrieved: True | Correct answer: True

What is the fee for not sending the set top box back after closing the account? | Fact retrieved: True | Correct answer: True



--- CHUNK SIZE COMPARISON ---

 Chunk size  Overlap  Chunks  Facts in top 3  Correct answers

        400       60      13              12               12

        200       30      25              11                8



Chunk size: 400 | Overlap: 60

cancellation_policy.txt | Chunks: 2

plan_change_policy.txt | Chunks: 3

recharge_and_refund_policy.txt | Chunks: 3

retention_offers_policy.txt | Chunks: 3

technical_support_policy.txt | Chunks: 2

Total chunks: 13



--- ACCEPTANCE CRITERIA ---

13 standard chunks: True

12 top-3 retrieval hits: True

12 top-1 retrieval hits: True

12 correct grounded answers: True

4 correct refusals: True

25 smaller chunks: True

11 facts in smaller chunks: True

8 correct smaller-chunk answers: True



RAG evaluation exported.

D4 EXECUTION COMPLETED.
```

#### D5 - Execution Results

```text
--- D5: RETENTION COPILOT ---



Chunk size: 400 | Overlap: 60

cancellation_policy.txt | Chunks: 2

plan_change_policy.txt | Chunks: 3

recharge_and_refund_policy.txt | Chunks: 3

retention_offers_policy.txt | Chunks: 3

technical_support_policy.txt | Chunks: 2

Total chunks: 13



Processing subscriber: TP00798

Saved churn probability: 0.8176

Rescored churn probability: 0.8176

Risk band: High

Tenure: 13

Failed recharges: 3

Segment: Premium

Recommendation: Offer an auto-renew setup call and a 7 day grace extension.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP02346

Saved churn probability: 0.727

Rescored churn probability: 0.727

Risk band: High

Tenure: 52

Failed recharges: 4

Segment: Premium

Recommendation: Offer an auto-renew setup call and a 7 day grace extension.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP02228

Saved churn probability: 0.5828

Rescored churn probability: 0.5828

Risk band: High

Tenure: 22

Failed recharges: 1

Segment: Premium

Recommendation: Offer a loyalty discount of 15 percent on the next three recharges.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP00923

Saved churn probability: 0.5319

Rescored churn probability: 0.5319

Risk band: High

Tenure: 46

Failed recharges: 1

Segment: Premium

Recommendation: Offer a loyalty discount of 15 percent on the next three recharges.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP00986

Saved churn probability: 0.7046

Rescored churn probability: 0.7046

Risk band: High

Tenure: 0

Failed recharges: 0

Segment: At-Risk

Recommendation: Offer a free add-on pack for 2 months.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP00453

Saved churn probability: 0.5758

Rescored churn probability: 0.5758

Risk band: High

Tenure: 6

Failed recharges: 1

Segment: At-Risk

Recommendation: Offer a free add-on pack for 2 months.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP00061

Saved churn probability: 0.6887

Rescored churn probability: 0.6887

Risk band: High

Tenure: 0

Failed recharges: 0

Segment: At-Risk

Recommendation: Offer a free add-on pack for 2 months.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP01620

Saved churn probability: 0.6533

Rescored churn probability: 0.6533

Risk band: High

Tenure: 5

Failed recharges: 1

Segment: At-Risk

Recommendation: Offer a free add-on pack for 2 months.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP00188

Saved churn probability: 0.6572

Rescored churn probability: 0.6572

Risk band: High

Tenure: 38

Failed recharges: 3

Segment: Established

Recommendation: Offer an auto-renew setup call and a 7 day grace extension.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP02317

Saved churn probability: 0.4429

Rescored churn probability: 0.4429

Risk band: High

Tenure: 34

Failed recharges: 2

Segment: Premium

Recommendation: Offer a loyalty discount of 15 percent on the next three recharges.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP01548

Saved churn probability: 0.3662

Rescored churn probability: 0.3662

Risk band: Medium

Tenure: 34

Failed recharges: 2

Segment: Premium

Recommendation: No retention offer applies; keep monitoring the account.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP01015

Saved churn probability: 0.4021

Rescored churn probability: 0.4021

Risk band: High

Tenure: 16

Failed recharges: 2

Segment: Premium

Recommendation: Offer a loyalty discount of 15 percent on the next three recharges.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP00834

Saved churn probability: 0.6513

Rescored churn probability: 0.6513

Risk band: High

Tenure: 10

Failed recharges: 2

Segment: At-Risk

Recommendation: Offer a free add-on pack for 2 months.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP00447

Saved churn probability: 0.4435

Rescored churn probability: 0.4435

Risk band: High

Tenure: 1

Failed recharges: 0

Segment: At-Risk

Recommendation: Offer a free add-on pack for 2 months.

Policy source: retention_offers_policy.txt

Validation: PASSED



Processing subscriber: TP02113

Saved churn probability: 0.7454

Rescored churn probability: 0.7454

Risk band: High

Tenure: 50

Failed recharges: 3

Segment: Established

Recommendation: Offer an auto-renew setup call and a 7 day grace extension.

Policy source: retention_offers_policy.txt

Validation: PASSED



--- RISK BAND DISTRIBUTION ---

High: 14

Medium: 1

Low: 0



--- RETENTION ACTIONS ---

4 - Offer an auto-renew setup call and a 7 day grace extension.

4 - Offer a loyalty discount of 15 percent on the next three recharges.

6 - Offer a free add-on pack for 2 months.

1 - No retention offer applies; keep monitoring the account.



--- ACCEPTANCE CRITERIA ---

15 subscribers processed: True

15 validated briefs: True

All model probabilities verified: True

All recommendations policy compliant: True

Recovered rate limits: 1

Manual review: 0



Retention briefs exported.



D5 COMPLETED SUCCESSFULLY.

ALL CAPSTONE CODING TASKS COMPLETED.
```


## Limitations and Next Steps

### Limitations

1. Synthetic data:
   The dataset is artificially generated and may not
   represent real-world subscriber behavior.

2. Single observation window:
   Features are constructed using a six-month window
   ending on March 31, 2026. Seasonal variations and
   changes in customer behavior are not evaluated.

3. Deterministic mock LLM:
   The language model is an offline simulation.
   Results do not establish the performance of a
   real production LLM.

4. Retrospective revenue prioritization:
   The priority list is based on held-out test
   subscribers with known outcomes. Prospective
   validation is required.

5. RAG threshold sensitivity:
   The separation between answerable and
   unanswerable questions is narrow. Changes in
   embeddings may affect borderline decisions.

6. Model generalizability:
   The churn model has not been externally validated
   on independent real-world subscriber datasets.

7. Policy coverage:
   The assistant is restricted to the five supplied
   policy documents and cannot reliably answer
   questions outside their coverage.

8. Revenue prediction:
   Predicted recharge amounts are estimates and
   do not guarantee actual future revenue.

### Next Steps

1. Validate the churn model using real subscriber data.
2. Perform temporal and external validation.
3. Monitor model performance and data drift.
4. Evaluate additional customer behavior features.
5. Test retention interventions prospectively.
6. Integrate a real LLM through the existing API client.
7. Expand the policy knowledge base.
8. Recalibrate the RAG threshold using independent data.
9. Implement human review for ambiguous recommendations.
10. Deploy a secure customer support dashboard.

The current implementation is a reproducible
proof of concept, not a production-ready system.


