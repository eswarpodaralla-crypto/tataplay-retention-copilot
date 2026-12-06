
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES
)

# Load cleaned data from Part A
subscribers = pd.read_csv(
    "data/clean/subscribers.csv"
)

recharges = pd.read_csv(
    "data/clean/recharges.csv"
)

# Build modelling dataset
df = build_features(subscribers, recharges)

print("\n--- B2: FEATURE ENGINEERING ---")

print("Total subscribers:", len(df))
print("Numeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", len(CATEGORICAL_FEATURES))
print("Total input features:", len(FEATURES))

print("Missing recency values:",
      df["recency_days"].isna().sum())

print("\nSample engineered features:")

print(df[[
    "subscriber_id",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]].head().to_string(index=False))




# =====================================
# B2.2 - DATA SPLITTING
# =====================================

# Separate the test dataset first
development, test = train_test_split(
    df,
    test_size=0.20,
    stratify=df["churned"],
    random_state=42
)

# Split development data into train and validation
train, validation = train_test_split(
    development,
    test_size=0.25,
    stratify=development["churned"],
    random_state=42
)

# Separate features and target
X_train = train[FEATURES].copy()
y_train = train["churned"].copy()

X_val = validation[FEATURES].copy()
y_val = validation["churned"].copy()

X_test = test[FEATURES].copy()
y_test = test["churned"].copy()

# Display split statistics
print("\n--- B2.2: DATA SPLITTING ---")

for name, dataset in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(
        name,
        "| Rows:", len(dataset),
        "| Churners:", dataset["churned"].sum(),
        "| Churn rate:",
        round(dataset["churned"].mean() * 100, 2)
    )

# Verify no subscriber overlaps between datasets
train_ids = set(train["subscriber_id"])
val_ids = set(validation["subscriber_id"])
test_ids = set(test["subscriber_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

print("\nNo subscriber overlap between datasets.")
print("DATA SPLITTING COMPLETED.")



# =====================================
# B2.3 - DATA LEAKAGE EXPERIMENT
# =====================================

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def make_preprocessor(numeric, categorical):
    """Create preprocessing pipelines for input features."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical)
    ])


# Model 1: Include leakage variables
leaky_numeric = NUMERIC_FEATURES + [
    "next_cycle_recharge_inr"
]

leaky_categorical = CATEGORICAL_FEATURES + [
    "closure_request_logged"
]

leaky_features = leaky_numeric + leaky_categorical

leaky_model = Pipeline([
    ("preprocessor", make_preprocessor(
        leaky_numeric, leaky_categorical
    )),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

leaky_model.fit(
    train[leaky_features],
    y_train
)

leaky_predictions = leaky_model.predict(
    validation[leaky_features]
)


# Model 2: Exclude leakage variables
clean_model = Pipeline([
    ("preprocessor", make_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

clean_model.fit(X_train, y_train)

clean_predictions = clean_model.predict(X_val)


# Compare validation performance
print("\n--- B2.3: DATA LEAKAGE EXPERIMENT ---")

leakage_results = pd.DataFrame([
    {
        "Model": "With leakage",
        "Accuracy": accuracy_score(
            y_val, leaky_predictions
        ),
        "F1 Score": f1_score(
            y_val, leaky_predictions
        )
    },
    {
        "Model": "Without leakage",
        "Accuracy": accuracy_score(
            y_val, clean_predictions
        ),
        "F1 Score": f1_score(
            y_val, clean_predictions
        )
    }
])

print(leakage_results.round(3).to_string(index=False))

print("\nLeakage variables excluded from final features.")

assert "closure_request_logged" not in FEATURES
assert "next_cycle_recharge_inr" not in FEATURES

print("DATA LEAKAGE EXPERIMENT COMPLETED.")




# =====================================
# B3 - PREPROCESSING VERIFICATION
# =====================================

# Retrieve the preprocessor fitted on training data
preprocessor = clean_model.named_steps["preprocessor"]

# Transform training and validation data
X_train_transformed = preprocessor.transform(X_train)
X_val_transformed = preprocessor.transform(X_val)

# Retrieve fitted numerical preprocessing pipeline
num_pipeline = preprocessor.named_transformers_["num"]

imputer = num_pipeline.named_steps["imputer"]
scaler = num_pipeline.named_steps["scaler"]

# Find the positions of age and tenure
age_index = NUMERIC_FEATURES.index("age")
tenure_index = NUMERIC_FEATURES.index("tenure_months")

# Verify preprocessing statistics
print("\n--- B3: PREPROCESSING ---")

print("Original features:", X_train.shape[1])

print("Transformed features:",
      X_train_transformed.shape[1])

print("Learned median age:",
      imputer.statistics_[age_index])

print("Training mean tenure:",
      round(scaler.mean_[tenure_index], 2))

print("Full dataset mean tenure:",
      round(df["tenure_months"].mean(), 2))

# Verify absence of missing values
for name, matrix in [
    ("Training", X_train_transformed),
    ("Validation", X_val_transformed)
]:
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    missing = np.isnan(matrix).sum()

    print(name, "missing values:", missing)

    assert missing == 0

print("\nPREPROCESSING VERIFICATION COMPLETED.")




# =====================================
# B4 - BASELINE MODELS AND OVERFITTING
# =====================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score


def make_model(estimator):
    """Create a model with leakage-free preprocessing."""

    return Pipeline([
        ("preprocessor", make_preprocessor(
            NUMERIC_FEATURES,
            CATEGORICAL_FEATURES
        )),
        ("model", estimator)
    ])


print("\n--- B4: BASELINE MODELS ---")

# 1. Majority-class baseline
baseline_predictions = np.zeros(len(y_val), dtype=int)

print("\nMajority-class baseline:")
print("Accuracy:",
      round(accuracy_score(y_val, baseline_predictions), 3))
print("F1:",
      round(f1_score(y_val, baseline_predictions), 3))


# 2. Logistic Regression
logistic_model = make_model(
    LogisticRegression(max_iter=1000)
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

print("\nLogistic Regression:")

print("Accuracy:", round(
    accuracy_score(y_val, logistic_predictions), 3
))

print("Precision:", round(
    precision_score(y_val, logistic_predictions), 3
))

print("Recall:", round(
    recall_score(y_val, logistic_predictions), 3
))

print("F1:", round(
    f1_score(y_val, logistic_predictions), 3
))


# 3. Unrestricted Decision Tree
tree_model = make_model(
    DecisionTreeClassifier(random_state=42)
)

tree_model.fit(X_train, y_train)

print("\nDecision Tree:")
print("Training accuracy:",
      round(tree_model.score(X_train, y_train), 3))

print("Validation F1:", round(
    f1_score(y_val, tree_model.predict(X_val)), 3
))


# 4. Random Forest
# Reuse the clean model from the leakage experiment

print("\nRandom Forest:")
print("Training accuracy:",
      round(clean_model.score(X_train, y_train), 3))

print("Validation F1:", round(
    f1_score(y_val, clean_model.predict(X_val)), 3
))


# =====================================
# DECISION TREE DEPTH EXPERIMENT
# =====================================

depth_results = []

for depth in range(1, 11):

    model = make_model(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    model.fit(X_train, y_train)

    depth_results.append({
        "Depth": depth,
        "Training Accuracy":
            model.score(X_train, y_train),
        "Validation F1":
            f1_score(y_val, model.predict(X_val))
    })

depth_results = pd.DataFrame(depth_results)

print("\n--- DECISION TREE DEPTH EXPERIMENT ---")

print(depth_results.round(3).to_string(index=False))

best_depth = depth_results.loc[
    depth_results["Validation F1"].idxmax(),
    "Depth"
]

print("\nBest decision tree depth:", int(best_depth))

print("BASELINE MODELS COMPLETED.")



# =====================================
# B5 - HYPERPARAMETER TUNING
# =====================================

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

print("\n--- B5: HYPERPARAMETER TUNING ---")

# Create stratified 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# =====================================
# LOGISTIC REGRESSION GRID SEARCH
# =====================================

logistic_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=make_model(
        LogisticRegression(max_iter=1000)
    ),
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("\nTuning Logistic Regression...")

logistic_search.fit(X_train, y_train)

print("\nBest Logistic Regression parameters:")
print(logistic_search.best_params_)

print("Best mean CV F1:",
      round(logistic_search.best_score_, 3))

print("CV standard deviation:",
      round(
          logistic_search.cv_results_[
              "std_test_score"
          ][logistic_search.best_index_],
          3
      ))

print("Combinations:",
      len(logistic_search.cv_results_["params"]))

print("CV fits:",
      len(logistic_search.cv_results_["params"]) * 5)


# =====================================
# RANDOM FOREST GRID SEARCH
# =====================================

forest_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    estimator=make_model(
        RandomForestClassifier(random_state=42)
    ),
    param_grid=forest_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("\nTuning Random Forest...")

forest_search.fit(X_train, y_train)

print("\nBest Random Forest parameters:")
print(forest_search.best_params_)

print("Best mean CV F1:",
      round(forest_search.best_score_, 3))

print("CV standard deviation:",
      round(
          forest_search.cv_results_[
              "std_test_score"
          ][forest_search.best_index_],
          3
      ))

print("Combinations:",
      len(forest_search.cv_results_["params"]))

print("CV fits:",
      len(forest_search.cv_results_["params"]) * 5)


# Store the two tuned models
best_logistic = logistic_search.best_estimator_
best_forest = forest_search.best_estimator_

print("\n--- CROSS-VALIDATION COMPARISON ---")

cv_results = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Mean CV F1": logistic_search.best_score_,
        "Standard Deviation":
            logistic_search.cv_results_[
                "std_test_score"
            ][logistic_search.best_index_]
    },
    {
        "Model": "Random Forest",
        "Mean CV F1": forest_search.best_score_,
        "Standard Deviation":
            forest_search.cv_results_[
                "std_test_score"
            ][forest_search.best_index_]
    }
])

print(cv_results.round(3).to_string(index=False))

print("\nHYPERPARAMETER TUNING COMPLETED.")



# =====================================
# B6 - COST-BASED THRESHOLD OPTIMIZATION
# =====================================

from sklearn.metrics import confusion_matrix

print("\n--- B6: THRESHOLD OPTIMIZATION ---")


def evaluate_threshold(y_true, probabilities, threshold):
    """Calculate classification metrics and financial cost."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = 1200 * fn + 300 * fp

    return {
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Cost": cost
    }


# The two models selected through GridSearchCV
models = {
    "Logistic Regression": best_logistic,
    "Random Forest": best_forest
}

best_thresholds = {}
validation_costs = {}

# Search thresholds using validation data only
for name, model in models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for value in range(10, 91, 5):

        threshold = value / 100

        result = evaluate_threshold(
            y_val,
            probabilities,
            threshold
        )

        results.append(result)

    results = pd.DataFrame(results)

    print(f"\n--- {name}: VALIDATION THRESHOLDS ---")

    print(results.round(3).to_string(index=False))

    # Select the threshold with minimum cost
    best_result = results.loc[
        results["Cost"].idxmin()
    ]

    best_thresholds[name] = float(
        best_result["Threshold"]
    )

    validation_costs[name] = int(
        best_result["Cost"]
    )

    print("\nBest threshold:", best_thresholds[name])

    print("Minimum validation cost:",
          validation_costs[name])


# =====================================
# SELECT FINAL MODEL BEFORE TESTING
# =====================================

selected_name = min(
    validation_costs,
    key=validation_costs.get
)

selected_model = models[selected_name]

selected_threshold = best_thresholds[selected_name]

print("\n--- FINAL MODEL SELECTION ---")

print("Selected model:", selected_name)

print("Selected threshold:", selected_threshold)

print("Selection based on validation cost:",
      validation_costs[selected_name])


# =====================================
# FINAL TEST SET EVALUATION
# =====================================

test_results = []

for name, model in models.items():

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    result = evaluate_threshold(
        y_test,
        probabilities,
        best_thresholds[name]
    )

    result["Model"] = name

    test_results.append(result)

test_results = pd.DataFrame(test_results)

print("\n--- FINAL TEST SET RESULTS ---")

print(test_results.round(3).to_string(index=False))


# =====================================
# COMPARE BUSINESS STRATEGIES
# =====================================

no_action_cost = int(1200 * y_test.sum())

offer_everybody_cost = int(
    300 * (y_test == 0).sum()
)

selected_result = test_results[
    test_results["Model"] == selected_name
].iloc[0]

selected_cost = selected_result["Cost"]

print("\n--- BUSINESS COST COMPARISON ---")

print("No action cost:", no_action_cost)

print("Offer everybody cost:", offer_everybody_cost)

print("Selected model cost:", selected_cost)

print("Money saved:",
      no_action_cost - selected_cost)

print("Percentage cost reduction:",
      round(
          (1 - selected_cost / no_action_cost) * 100,
          2
      ))


# =====================================
# VERIFY ACCEPTANCE CRITERIA
# =====================================

print("\n--- ACCEPTANCE CRITERIA ---")

print("Cost <= 60% of no action:",
      selected_cost <= 0.60 * no_action_cost)

print("Recall >= 0.55:",
      selected_result["Recall"] >= 0.55)

print("F1 >= 0.50:",
      selected_result["F1"] >= 0.50)

print("\nTHRESHOLD OPTIMIZATION COMPLETED.")



# =====================================
# B6 - COST-BASED THRESHOLD OPTIMIZATION
# =====================================

from sklearn.metrics import confusion_matrix

print("\n--- B6: THRESHOLD OPTIMIZATION ---")


def evaluate_threshold(y_true, probabilities, threshold):
    """Calculate classification metrics and financial cost."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = 1200 * fn + 300 * fp

    return {
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Cost": cost
    }


# The two models selected through GridSearchCV
models = {
    "Logistic Regression": best_logistic,
    "Random Forest": best_forest
}

best_thresholds = {}
validation_costs = {}

# Search thresholds using validation data only
for name, model in models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    results = []

    for value in range(10, 91, 5):

        threshold = value / 100

        result = evaluate_threshold(
            y_val,
            probabilities,
            threshold
        )

        results.append(result)

    results = pd.DataFrame(results)

    print(f"\n--- {name}: VALIDATION THRESHOLDS ---")

    print(results.round(3).to_string(index=False))

    # Select the threshold with minimum cost
    best_result = results.loc[
        results["Cost"].idxmin()
    ]

    best_thresholds[name] = float(
        best_result["Threshold"]
    )

    validation_costs[name] = int(
        best_result["Cost"]
    )

    print("\nBest threshold:", best_thresholds[name])

    print("Minimum validation cost:",
          validation_costs[name])


# =====================================
# SELECT FINAL MODEL BEFORE TESTING
# =====================================

selected_name = min(
    validation_costs,
    key=validation_costs.get
)

selected_model = models[selected_name]

selected_threshold = best_thresholds[selected_name]

print("\n--- FINAL MODEL SELECTION ---")

print("Selected model:", selected_name)

print("Selected threshold:", selected_threshold)

print("Selection based on validation cost:",
      validation_costs[selected_name])


# =====================================
# FINAL TEST SET EVALUATION
# =====================================

test_results = []

for name, model in models.items():

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    result = evaluate_threshold(
        y_test,
        probabilities,
        best_thresholds[name]
    )

    result["Model"] = name

    test_results.append(result)

test_results = pd.DataFrame(test_results)

print("\n--- FINAL TEST SET RESULTS ---")

print(test_results.round(3).to_string(index=False))


# =====================================
# COMPARE BUSINESS STRATEGIES
# =====================================

no_action_cost = int(1200 * y_test.sum())

offer_everybody_cost = int(
    300 * (y_test == 0).sum()
)

selected_result = test_results[
    test_results["Model"] == selected_name
].iloc[0]

selected_cost = selected_result["Cost"]

print("\n--- BUSINESS COST COMPARISON ---")

print("No action cost:", no_action_cost)

print("Offer everybody cost:", offer_everybody_cost)

print("Selected model cost:", selected_cost)

print("Money saved:",
      no_action_cost - selected_cost)

print("Percentage cost reduction:",
      round(
          (1 - selected_cost / no_action_cost) * 100,
          2
      ))


# =====================================
# VERIFY ACCEPTANCE CRITERIA
# =====================================

print("\n--- ACCEPTANCE CRITERIA ---")

print("Cost <= 60% of no action:",
      selected_cost <= 0.60 * no_action_cost)

print("Recall >= 0.55:",
      selected_result["Recall"] >= 0.55)

print("F1 >= 0.50:",
      selected_result["F1"] >= 0.50)

print("\nTHRESHOLD OPTIMIZATION COMPLETED.")



# =====================================
# B7 - FEATURE IMPORTANCE AND MODEL SAVING
# =====================================

import joblib
import json
from pathlib import Path

print("\n--- B7: FEATURE IMPORTANCE ---")

# Random Forest feature importance
forest_feature_names = (
    best_forest.named_steps["preprocessor"]
    .get_feature_names_out()
)

forest_importance = pd.DataFrame({
    "Feature": forest_feature_names,
    "Importance": (
        best_forest.named_steps["model"]
        .feature_importances_
    )
})

forest_importance = forest_importance.sort_values(
    "Importance",
    ascending=False
)

print("\nTop 5 Random Forest features:")

print(
    forest_importance.head(5)
    .round(4)
    .to_string(index=False)
)


# =====================================
# LOGISTIC REGRESSION COEFFICIENTS
# =====================================

logistic_feature_names = (
    best_logistic.named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = pd.DataFrame({
    "Feature": logistic_feature_names,
    "Coefficient": (
        best_logistic.named_steps["model"]
        .coef_[0]
    )
})

important_features = [
    "num__support_calls_90d",
    "num__tenure_months",
    "num__n_failed_6m"
]

print("\nSelected Logistic Regression coefficients:")

print(
    coefficients[
        coefficients["Feature"].isin(important_features)
    ].round(4).to_string(index=False)
)


# =====================================
# CREATE OUTPUT DIRECTORY
# =====================================

Path("outputs").mkdir(
    parents=True,
    exist_ok=True
)


# =====================================
# SAVE THE SELECTED MODEL
# =====================================

joblib.dump(
    selected_model,
    "outputs/churn_model.joblib"
)

print("\nSelected model:", selected_name)
print("Selected threshold:", selected_threshold)

print("Model saved successfully.")


# Save decision threshold separately
with open(
    "outputs/model_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "model": selected_name,
        "threshold": float(selected_threshold),
        "validation_cost": int(
            validation_costs[selected_name]
        )
    }, f, indent=2)


# =====================================
# RELOAD AND VERIFY THE MODEL
# =====================================

loaded_model = joblib.load(
    "outputs/churn_model.joblib"
)

original_probabilities = (
    selected_model.predict_proba(X_test)[:, 1]
)

reloaded_probabilities = (
    loaded_model.predict_proba(X_test)[:, 1]
)

assert np.array_equal(
    original_probabilities,
    reloaded_probabilities
)

original_predictions = (
    original_probabilities >= selected_threshold
).astype(int)

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

assert np.array_equal(
    original_predictions,
    reloaded_predictions
)

print("Reloaded probabilities match: True")
print("Reloaded predictions match: True")


# =====================================
# EXPORT TEST SUBSCRIBER SCORES
# =====================================

test_scores = pd.DataFrame({
    "subscriber_id":
        test["subscriber_id"].to_numpy(),

    "churn_probability":
        reloaded_probabilities,

    "churned":
        y_test.to_numpy()
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

assert len(test_scores) == 480

print("\nTest scores exported successfully.")

print("Test score rows:", len(test_scores))

print("\nSample test scores:")

print(
    test_scores.head(10)
    .to_string(index=False)
)

print("\nPART B COMPLETED SUCCESSFULLY.")


