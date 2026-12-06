
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================
# C1 - K-MEANS CLUSTERING
# =====================================

subscribers = pd.read_csv(
    "data/clean/subscribers.csv"
)

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features]

# Standardise the three clustering features
cluster_scaler = StandardScaler()

X_scaled = cluster_scaler.fit_transform(
    X_cluster
)

print("\n--- C1: K-MEANS CLUSTERING ---")

print("Subscribers:", len(X_cluster))
print("Clustering features:", len(cluster_features))

# Evaluate K from 2 to 8
cluster_results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    cluster_results.append({
        "K": k,
        "Inertia": kmeans.inertia_,
        "Silhouette": silhouette_score(
            X_scaled, labels
        )
    })

cluster_results = pd.DataFrame(
    cluster_results
)

print("\n--- CLUSTER EVALUATION ---")

print(
    cluster_results.round(3)
    .to_string(index=False)
)

# Select four clusters for interpretability
final_k = 4

final_kmeans = KMeans(
    n_clusters=final_k,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = (
    final_kmeans.fit_predict(X_scaled)
)

print("\nSelected K:", final_k)

print("K-MEANS CLUSTERING COMPLETED.")




# =====================================
# C2 - CUSTOMER PROFILING
# =====================================

from pathlib import Path

print("\n--- C2: CUSTOMER PROFILING ---")

# Calculate segment characteristics
profiles = subscribers.groupby("segment_id").agg(
    Size=("subscriber_id", "count"),
    Mean_Tenure=("tenure_months", "mean"),
    Mean_Hours=("hours_watched_per_week", "mean"),
    Mean_Recharge=("monthly_recharge_inr", "mean"),
    Churn_Rate=("churned", "mean")
)

profiles["Churn_Rate"] *= 100

# Identify Premium and At-Risk segments
premium_id = profiles["Mean_Recharge"].idxmax()

risk_id = profiles["Churn_Rate"].idxmax()

segment_names = {
    premium_id: "Premium",
    risk_id: "At-Risk"
}

# Name remaining segments
remaining = [
    i for i in profiles.index
    if i not in segment_names
]

remaining = sorted(
    remaining,
    key=lambda i: profiles.loc[i, "Mean_Recharge"]
)

segment_names[remaining[0]] = "Budget"
segment_names[remaining[1]] = "Established"

subscribers["segment_name"] = (
    subscribers["segment_id"].map(segment_names)
)

profiles["Segment_Name"] = (
    profiles.index.map(segment_names)
)

# Recommend business actions
actions = {
    "Premium": "Personalized loyalty benefits",
    "At-Risk": "Prioritize retention interventions",
    "Budget": "Recommend affordable plans",
    "Established": "Encourage relevant upgrades"
}

profiles["Recommended_Action"] = (
    profiles["Segment_Name"].map(actions)
)

print("\n--- SEGMENT PROFILES ---")

print(profiles.round(2).to_string())


# =====================================
# MANUAL CENTROID ASSIGNMENT
# =====================================

print("\n--- NEW SUBSCRIBER ASSIGNMENT ---")

# New subscriber:
# Tenure = 4 months
# Weekly viewing = 15 hours
# Monthly recharge = INR 520

new_customer = pd.DataFrame(
    [[4, 15, 520]],
    columns=cluster_features
)

# Manual standardisation
new_scaled = (
    new_customer.to_numpy()[0]
    - cluster_scaler.mean_
) / cluster_scaler.scale_

print("Scaler means:", cluster_scaler.mean_)
print("Scaler standard deviations:",
      cluster_scaler.scale_)

print("Original values:",
      new_customer.to_numpy()[0])

print("Standardised values:",
      np.round(new_scaled, 4))

# Calculate Euclidean distances manually
distances = []

for i, centroid in enumerate(
    final_kmeans.cluster_centers_
):

    distance = np.sqrt(
        np.sum((new_scaled - centroid) ** 2)
    )

    distances.append(distance)

    print(
        "Cluster:", i,
        "| Segment:", segment_names[i],
        "| Centroid:", np.round(centroid, 4),
        "| Distance:", round(distance, 4)
    )

# Select the nearest centroid
manual_cluster = int(np.argmin(distances))

# Verify using KMeans.predict
predicted_cluster = int(
    final_kmeans.predict(
        cluster_scaler.transform(new_customer)
    )[0]
)

print("\nManual cluster:", manual_cluster)

print("Predicted cluster:", predicted_cluster)

print("Assigned segment:",
      segment_names[manual_cluster])

print("Nearest distance:",
      round(min(distances), 4))

assert manual_cluster == predicted_cluster

print("Manual assignment matches prediction: True")


# =====================================
# EXPORT SEGMENTS
# =====================================

Path("outputs").mkdir(
    parents=True,
    exist_ok=True
)

segments = subscribers[[
    "subscriber_id",
    "segment_id",
    "segment_name"
]]

segments.to_csv(
    "outputs/segments.csv",
    index=False
)

assert len(segments) == 2400

print("\nSegments exported:", len(segments))

print("CUSTOMER PROFILING COMPLETED.")



# =====================================
# C3 - CORRELATION AND REGRESSION
# =====================================

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)

from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

print("\n--- C3: CORRELATION ANALYSIS ---")

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[
    correlation_features
].corr()

print(correlation_matrix.round(3).to_string())

print("\nHighly correlated feature pairs:")

for i in range(len(correlation_features)):

    for j in range(i + 1, len(correlation_features)):

        value = correlation_matrix.iloc[i, j]

        if abs(value) > 0.9:

            print(
                correlation_features[i],
                "<->",
                correlation_features[j],
                ":",
                round(value, 3)
            )


# =====================================
# PREPARE REGRESSION DATA
# =====================================

regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Use only retained subscribers
retained = subscribers[
    subscribers["churned"] == 0
].copy()

X_reg = retained[regression_features]

y_reg = retained["next_cycle_recharge_inr"]

X_reg_train, X_reg_test, y_reg_train, y_reg_test = (
    train_test_split(
        X_reg,
        y_reg,
        test_size=0.20,
        random_state=42
    )
)

print("\n--- REGRESSION DATA SPLIT ---")

print("Retained subscribers:", len(retained))
print("Training rows:", len(X_reg_train))
print("Testing rows:", len(X_reg_test))


# =====================================
# CREATE REGRESSION PIPELINE
# =====================================

def regression_pipeline(estimator):
    """Scale numeric inputs and fit regression."""

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator)
    ])


# =====================================
# LINEAR REGRESSION
# =====================================

linear_model = regression_pipeline(
    LinearRegression()
)

linear_model.fit(
    X_reg_train,
    y_reg_train
)

linear_cv = cross_val_score(
    linear_model,
    X_reg_train,
    y_reg_train,
    cv=5,
    scoring="r2"
).mean()


# =====================================
# RIDGE AND LASSO TUNING
# =====================================

alpha_grid = {
    "model__alpha": [
        0.001, 0.01, 0.1, 0.5, 1,
        2, 3, 10, 30, 100
    ]
}

ridge_search = GridSearchCV(
    regression_pipeline(Ridge()),
    alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_search.fit(
    X_reg_train,
    y_reg_train
)

lasso_search = GridSearchCV(
    regression_pipeline(
        Lasso(max_iter=10000)
    ),
    alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search.fit(
    X_reg_train,
    y_reg_train
)

best_ridge = ridge_search.best_estimator_

best_lasso = lasso_search.best_estimator_

print("\nBest Ridge alpha:",
      ridge_search.best_params_["model__alpha"])

print("Best Lasso alpha:",
      lasso_search.best_params_["model__alpha"])


# =====================================
# REGRESSION MODEL EVALUATION
# =====================================

regression_models = [
    (
        "Linear Regression",
        linear_model,
        None,
        linear_cv
    ),
    (
        "Ridge",
        best_ridge,
        ridge_search.best_params_["model__alpha"],
        ridge_search.best_score_
    ),
    (
        "Lasso",
        best_lasso,
        lasso_search.best_params_["model__alpha"],
        lasso_search.best_score_
    )
]

regression_results = []

for name, model, alpha, cv_r2 in regression_models:

    predictions = model.predict(X_reg_test)

    regression_results.append({
        "Model": name,
        "Alpha": alpha,
        "CV R2": cv_r2,
        "Test R2": r2_score(
            y_reg_test, predictions
        ),
        "MAE": mean_absolute_error(
            y_reg_test, predictions
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_reg_test, predictions
            )
        )
    })

regression_results = pd.DataFrame(
    regression_results
)

print("\n--- REGRESSION MODEL COMPARISON ---")

print(
    regression_results.round(4)
    .to_string(index=False)
)


# =====================================
# LASSO FEATURE SELECTION
# =====================================

lasso_coefficients = pd.DataFrame({
    "Feature": regression_features,
    "Coefficient":
        best_lasso.named_steps["model"].coef_
})

print("\n--- LASSO COEFFICIENTS ---")

print(
    lasso_coefficients.round(5)
    .to_string(index=False)
)

zero_features = lasso_coefficients.loc[
    lasso_coefficients["Coefficient"] == 0,
    "Feature"
].tolist()

print("\nFeatures removed by Lasso:")

print(zero_features)


# =====================================
# COEFFICIENT STABILITY EXPERIMENT
# =====================================

linear_coefs = []
ridge_coefs = []

hours_index = regression_features.index(
    "hours_watched_per_week"
)

for k in range(5):

    X_sample = X_reg_train.sample(
        frac=0.8,
        random_state=k
    )

    y_sample = y_reg_train.loc[
        X_sample.index
    ]

    sample_linear = regression_pipeline(
        LinearRegression()
    )

    sample_ridge = regression_pipeline(
        Ridge(alpha=30)
    )

    sample_linear.fit(
        X_sample,
        y_sample
    )

    sample_ridge.fit(
        X_sample,
        y_sample
    )

    linear_coefs.append(
        sample_linear.named_steps["model"]
        .coef_[hours_index]
    )

    ridge_coefs.append(
        sample_ridge.named_steps["model"]
        .coef_[hours_index]
    )

stability_results = pd.DataFrame({
    "Sample": range(1, 6),
    "Linear Coefficient": linear_coefs,
    "Ridge Coefficient": ridge_coefs
})

print("\n--- COEFFICIENT STABILITY ---")

print(
    stability_results.round(4)
    .to_string(index=False)
)

linear_sd = np.std(linear_coefs, ddof=0)

ridge_sd = np.std(ridge_coefs, ddof=0)

print("\nLinear Regression coefficient SD:",
      round(linear_sd, 4))

print("Ridge coefficient SD:",
      round(ridge_sd, 4))

print("Ridge improves stability:",
      ridge_sd < linear_sd)

print("\nREGRESSION ANALYSIS COMPLETED.")



# =====================================
# C4 - REVENUE AT RISK
# =====================================

print("\n--- C4: REVENUE AT RISK ---")

# Load churn probabilities from Part B
test_scores = pd.read_csv(
    "outputs/test_scores.csv"
)

print("Test subscribers:", len(test_scores))

# Merge subscriber features and segments
priority_data = test_scores.merge(
    subscribers[
        ["subscriber_id", "segment_name"]
        + regression_features
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

assert len(priority_data) == 480

# Predict next-cycle recharge using Ridge
# Include all test subscribers, even churners

priority_data["predicted_next_recharge_inr"] = (
    best_ridge.predict(
        priority_data[regression_features]
    )
)

# Calculate expected revenue at risk
priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

# Sort customers by revenue at risk
priority_data = priority_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
)

# Select the top 15 customers
top_15 = priority_data.head(15).copy()

# Retain required output columns
top_15 = top_15[[
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned"
]]

# Save the retention priority list
top_15.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\n--- TOP 15 PRIORITY SUBSCRIBERS ---")

print(
    top_15.round(4).to_string(index=False)
)

# Calculate combined revenue at risk
total_risk = top_15[
    "revenue_at_risk_inr"
].sum()

actual_churners = int(
    top_15["churned"].sum()
)

print("\nTotal revenue at risk:",
      round(total_risk, 2))

print("Actual churners among top 15:",
      actual_churners)

print("Churn rate among top 15:",
      round(actual_churners / 15 * 100, 2))

print("Overall churn rate:",
      round(subscribers["churned"].mean() * 100, 2))

# Acceptance criteria
assert len(top_15) == 15

print("\n--- ACCEPTANCE CRITERIA ---")

print("15 priority subscribers:",
      len(top_15) == 15)

print("At least 9 actual churners:",
      actual_churners >= 9)

print("\nRetention priority file saved.")

print("PART C COMPLETED SUCCESSFULLY.")

