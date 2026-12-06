
import pandas as pd

# =====================================
# SHARED FEATURE ENGINEERING
# =====================================

SNAPSHOT = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)


# =====================================
# BUILD FEATURES
# =====================================

def build_features(subscribers, recharges):
    """Build subscriber features as of March 31, 2026."""

    r = recharges.copy()

    # Convert recharge dates
    r["recharge_date"] = pd.to_datetime(
        r["recharge_date"]
    )

    # Select six-month observation window
    r = r[
        (
            r["recharge_date"]
            >= pd.Timestamp("2025-10-01")
        )
        & (
            r["recharge_date"]
            <= SNAPSHOT
        )
    ]

    # Successful and failed recharges
    success = r[
        r["status"] == "success"
    ]

    failed = r[
        r["status"] == "failed"
    ]

    # Count successful recharges
    success_count = success.groupby(
        "subscriber_id"
    ).size()

    # Count failed recharges
    failed_count = failed.groupby(
        "subscriber_id"
    ).size()

    # Most recent successful recharge
    last_success = success.groupby(
        "subscriber_id"
    )["recharge_date"].max()

    df = subscribers.copy()

    # Successful recharge feature
    df["n_success_6m"] = (
        df["subscriber_id"]
        .map(success_count.to_dict())
        .fillna(0)
        .astype(int)
    )

    # Failed recharge feature
    df["n_failed_6m"] = (
        df["subscriber_id"]
        .map(failed_count.to_dict())
        .fillna(0)
        .astype(int)
    )

    # =================================
    # CORRECTED RECENCY CALCULATION
    # =================================

    # Calculate numerical days BEFORE mapping.
    # This avoids mapping an empty datetime Series.

    recency_by_id = (
        SNAPSHOT - last_success
    ).dt.days

    df["recency_days"] = (
        df["subscriber_id"]
        .map(recency_by_id.to_dict())
        .astype("float64")
    )

    # Subscribers without successful recharges
    # retain NaN for median imputation by the model.

    return df

