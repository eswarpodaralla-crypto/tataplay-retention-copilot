
import json
import sqlite3
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from collections import Counter
from typing import Literal

from pydantic import BaseModel

from langchain_core.output_parsers import (
    PydanticOutputParser
)

from langchain_core.exceptions import (
    OutputParserException
)

from features import (
    build_features,
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

from part_d4 import (
    build_collection,
    retrieve
)

from llm_client import (
    call_llm,
    reset_stats,
    STATS
)

import mock_llm


# =====================================
# D5 - RETENTION COPILOT
# =====================================

DATABASE = "data/tataplay.db"

POLICY_SOURCE = "retention_offers_policy.txt"

model = joblib.load(
    "outputs/churn_model.joblib"
)

priority = pd.read_csv(
    "outputs/retention_priority.csv"
).set_index("subscriber_id")

segments = pd.read_csv(
    "outputs/segments.csv"
).set_index("subscriber_id")


# =====================================
# PYDANTIC SCHEMA
# =====================================

class RetentionBrief(BaseModel):
    """Validated retention recommendation."""

    subscriber_id: str

    risk_band: Literal[
        "High",
        "Medium",
        "Low"
    ]

    recommended_action: str

    policy_source: str


parser = PydanticOutputParser(
    pydantic_object=RetentionBrief
)


# =====================================
# RISK BAND CLASSIFICATION
# =====================================

def get_risk_band(probability):
    """Convert probability into a risk band."""

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


# =====================================
# EXPECTED POLICY ACTION
# =====================================

def expected_action(risk_band, tenure, failed):
    """Determine the policy-compliant action."""

    if risk_band != "High":

        return (
            "No retention offer applies; "
            "keep monitoring the account."
        )

    if failed >= 3:

        return (
            "Offer an auto-renew setup call "
            "and a 7 day grace extension."
        )

    if tenure >= 12:

        return (
            "Offer a loyalty discount of "
            "15 percent on the next three "
            "recharges."
        )

    return (
        "Offer a free add-on pack "
        "for 2 months."
    )


# =====================================
# CORRECT FEATURE DATA TYPES
# =====================================

def normalize_features(features):
    """Correct numeric and categorical data types."""

    features = features.copy()

    # Numerical columns:
    # Convert None, NaT and missing values to NaN

    for col in NUMERIC_FEATURES:

        values = []

        for value in features[col]:

            if pd.isna(value):

                values.append(np.nan)

            else:

                values.append(float(value))

        features[col] = pd.Series(
            values,
            index=features.index,
            dtype="float64"
        )

    # Categorical columns:
    # Preserve categories and normalize missing values

    for col in CATEGORICAL_FEATURES:

        values = [
            np.nan if pd.isna(value) else value
            for value in features[col]
        ]

        features[col] = pd.Series(
            values,
            index=features.index,
            dtype="object"
        )

    return features


# =====================================
# LOAD SUBSCRIBER FROM SQLITE
# =====================================

def load_subscriber(subscriber_id):
    """Read subscriber facts and recharge history."""

    with sqlite3.connect(DATABASE) as connection:

        subscriber = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,)
        )

        recharges = pd.read_sql_query(
            """
            SELECT *
            FROM recharges
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,)
        )

        sql_facts = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,

                COALESCE(
                    SUM(
                        CASE
                            WHEN r.status = 'failed'
                            THEN 1
                            ELSE 0
                        END
                    ), 0
                ) AS n_failed_6m

            FROM subscribers AS s

            LEFT JOIN recharges AS r

                ON s.subscriber_id = r.subscriber_id

                AND DATE(r.recharge_date)
                    BETWEEN '2025-10-01'
                    AND '2026-03-31'

            WHERE s.subscriber_id = ?

            GROUP BY
                s.subscriber_id,
                s.tenure_months
            """,
            connection,
            params=(subscriber_id,)
        )

    assert len(subscriber) == 1, (
        f"Subscriber not found: {subscriber_id}"
    )

    assert len(sql_facts) == 1

    tenure = int(
        sql_facts.iloc[0]["tenure_months"]
    )

    failed = int(
        sql_facts.iloc[0]["n_failed_6m"]
    )

    # Ensure recharge dates are valid datetime values

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    # Reuse Part B feature engineering

    features = build_features(
        subscriber,
        recharges
    )

    # IMPORTANT CORRECTION:
    # Explicitly normalize all model input columns

    features = normalize_features(features)

    # Verify SQL and Python recharge counts

    assert int(
        features.iloc[0]["n_failed_6m"]
    ) == failed, (
        f"Recharge count mismatch: {subscriber_id}"
    )

    return features, tenure, failed


# =====================================
# BUILD PERSONALIZED RETENTION BRIEF
# =====================================

def build_brief(subscriber_id):
    """Generate and validate a retention brief."""

    subscriber_id = str(subscriber_id)

    features, tenure, failed = load_subscriber(
        subscriber_id
    )

    # Read saved churn probability

    saved_probability = float(
        priority.loc[
            subscriber_id,
            "churn_probability"
        ]
    )

    # Re-score using saved ML pipeline

    rescored_probability = float(
        model.predict_proba(
            features[FEATURES]
        )[0, 1]
    )

    # Verify model probability consistency

    assert round(
        saved_probability, 4
    ) == round(
        rescored_probability, 4
    ), (
        f"Probability mismatch for {subscriber_id}: "
        f"saved={saved_probability}, "
        f"rescored={rescored_probability}"
    )

    risk_band = get_risk_band(
        saved_probability
    )

    segment = str(
        segments.loc[
            subscriber_id,
            "segment_name"
        ]
    )

    # Retrieve relevant retention policy

    query = (
        f"retention offer for a {risk_band} "
        f"risk subscriber with {tenure} "
        f"months tenure and {failed} "
        "failed recharges"
    )

    hits = retrieve(
        query,
        k=3
    )

    context = "\n\n".join(
        f"[{hit['source']}]\n{hit['text']}"
        for hit in hits
    )

    # Prepare subscriber facts

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": saved_probability,
        "rescored_probability": rescored_probability,
        "risk_band": risk_band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed,
        "segment": segment
    }

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed}\n"
        f"segment: {segment}\n"
        "\nPOLICY CONTEXT:\n"
        + context
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. "
                "Reply with one JSON object only. "
                "Use only the supplied policy context. "
                + parser.get_format_instructions()
            )
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    last_error = ""

    # First attempt plus two retries

    for attempt in range(1, 4):

        raw = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:

            brief = parser.parse(raw)

            # Subscriber identity validation

            if brief.subscriber_id != subscriber_id:

                raise ValueError(
                    "Subscriber ID mismatch"
                )

            # Risk band validation

            if brief.risk_band != risk_band:

                raise ValueError(
                    "Risk band mismatch"
                )

            # Policy source validation

            if brief.policy_source != POLICY_SOURCE:

                raise ValueError(
                    "Incorrect retention policy source"
                )

            if not (
                Path("data/policies")
                / brief.policy_source
            ).is_file():

                raise ValueError(
                    "Policy file does not exist"
                )

            if brief.policy_source not in [
                hit["source"] for hit in hits
            ]:

                raise ValueError(
                    "Policy source was not retrieved"
                )

            # Validate recommendation

            expected = expected_action(
                risk_band,
                tenure,
                failed
            )

            if brief.recommended_action != expected:

                raise ValueError(
                    "Recommendation violates policy. "
                    f"Received: {brief.recommended_action}"
                )

            return {
                "facts": facts,
                "status": "valid",
                "attempts": attempt,
                "brief": brief.model_dump()
            }

        except (
            OutputParserException,
            ValueError
        ) as error:

            last_error = str(error)

            print(
                f"Validation attempt {attempt} failed "
                f"for {subscriber_id}: {last_error}"
            )

            if attempt < 3:

                messages.extend([
                    {
                        "role": "assistant",
                        "content": raw
                    },
                    {
                        "role": "user",
                        "content": (
                            "VALIDATION ERROR: "
                            + last_error
                            + "\n\n"
                            + user_message
                        )
                    }
                ])

    # Graceful failure after three attempts

    return {
        "facts": facts,
        "status": "manual_review",
        "attempts": 3,
        "brief": None,
        "error": last_error
    }


# =====================================
# EXECUTE COMPLETE RETENTION COPILOT
# =====================================

def main():
    """Generate briefs for all priority subscribers."""

    print("\n--- D5: RETENTION COPILOT ---")

    mock_llm.reset()
    reset_stats()

    build_collection(
        size=400,
        overlap=60
    )

    results = []

    risk_counts = Counter()

    action_counts = Counter()

    assert len(priority) == 15

    for subscriber_id in priority.index:

        print(
            "\nProcessing subscriber:",
            subscriber_id
        )

        result = build_brief(
            subscriber_id
        )

        results.append(result)

        facts = result["facts"]

        risk_counts[
            facts["risk_band"]
        ] += 1

        print(
            "Saved churn probability:",
            round(
                facts["churn_probability"],
                4
            )
        )

        print(
            "Rescored churn probability:",
            round(
                facts["rescored_probability"],
                4
            )
        )

        print(
            "Risk band:",
            facts["risk_band"]
        )

        print(
            "Tenure:",
            facts["tenure_months"]
        )

        print(
            "Failed recharges:",
            facts["failed_recharges_6m"]
        )

        print(
            "Segment:",
            facts["segment"]
        )

        if result["status"] == "valid":

            brief = result["brief"]

            action = brief[
                "recommended_action"
            ]

            action_counts[action] += 1

            print(
                "Recommendation:",
                action
            )

            print(
                "Policy source:",
                brief["policy_source"]
            )

            print("Validation: PASSED")

        else:

            print(
                "Validation: MANUAL REVIEW"
            )


    # =================================
    # EXPORT FINAL RETENTION BRIEFS
    # =================================

    Path("outputs").mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        "outputs/retention_briefs.jsonl",
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    valid_count = sum(
        result["status"] == "valid"
        for result in results
    )

    probabilities_verified = all(
        round(
            result["facts"]["churn_probability"],
            4
        ) == round(
            result["facts"]["rescored_probability"],
            4
        )
        for result in results
    )

    policy_compliant = all(
        result["status"] == "valid"
        and result["brief"]["policy_source"]
            == POLICY_SOURCE
        and result["brief"]["recommended_action"]
            == expected_action(
                result["facts"]["risk_band"],
                result["facts"]["tenure_months"],
                result["facts"]["failed_recharges_6m"]
            )
        for result in results
    )

    # =================================
    # FINAL RESULTS
    # =================================

    print("\n--- RISK BAND DISTRIBUTION ---")

    for band in [
        "High",
        "Medium",
        "Low"
    ]:

        print(
            band + ":",
            risk_counts[band]
        )

    print("\n--- RETENTION ACTIONS ---")

    for action, count in action_counts.items():

        print(
            count,
            "-",
            action
        )

    print("\n--- ACCEPTANCE CRITERIA ---")

    print(
        "15 subscribers processed:",
        len(results) == 15
    )

    print(
        "15 validated briefs:",
        valid_count == 15
    )

    print(
        "All model probabilities verified:",
        probabilities_verified
    )

    print(
        "All recommendations policy compliant:",
        policy_compliant
    )

    print(
        "Recovered rate limits:",
        STATS["recovered"]
    )

    print(
        "Manual review:",
        len(results) - valid_count
    )

    print("\nRetention briefs exported.")

    assert len(results) == 15

    assert probabilities_verified

    assert valid_count == 15, (
        "Some briefs require manual review."
    )

    assert policy_compliant

    print(
        "\nD5 COMPLETED SUCCESSFULLY."
    )

    print(
        "ALL CAPSTONE CODING TASKS COMPLETED."
    )


if __name__ == "__main__":
    main()

