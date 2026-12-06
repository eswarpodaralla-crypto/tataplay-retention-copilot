
import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# Display dataset dimensions
print("\n--- DATASET SHAPES ---")
print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)
print("Plans:", plans.shape)

# Audit function
def audit_data(df, name):
    print(f"\n--- {name.upper()} AUDIT ---")

    audit = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Missing Count": df.isna().sum(),
        "Missing Percentage": (
            df.isna().mean() * 100
        ).round(2)
    })

    print(audit.to_string())
    print("\nDuplicate rows:", df.duplicated().sum())

# Perform data audit
audit_data(subscribers, "Subscribers")
audit_data(recharges, "Recharges")


# Additional subscriber audit checks

print("\n--- DETAILED SUBSCRIBER AUDIT ---")

print("Distinct subscribers:",
      subscribers["subscriber_id"].nunique())

print("Invalid ages:",
      ((subscribers["age"] < 10) |
       (subscribers["age"] > 100)).sum())

print("Distinct city spellings:",
      subscribers["city"].nunique())

print("Distinct auto-renew spellings:",
      subscribers["auto_renew"].nunique())

# Additional recharge audit checks

print("\n--- DETAILED RECHARGE AUDIT ---")

print("Distinct recharge IDs:",
      recharges["recharge_id"].nunique())

print("Non-numeric amounts:",
      pd.to_numeric(
          recharges["amount_inr"],
          errors="coerce"
      ).isna().sum())

print("Distinct status spellings:",
      recharges["status"].nunique())

print("Orphan recharge rows:",
      (~recharges["subscriber_id"].isin(
          subscribers["subscriber_id"]
      )).sum())



# =====================================
# A3 - CLEAN SUBSCRIBERS
# =====================================

from pathlib import Path
import numpy as np

clean_subscribers = subscribers.drop_duplicates().copy()

# Standardise city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

old_city = clean_subscribers["city"].copy()

clean_subscribers["city"] = (
    old_city.str.strip().str.lower().map(city_mapping)
)

print("\nCity values corrected:",
      (old_city != clean_subscribers["city"]).sum())

# Standardise auto-renew values
old_auto = clean_subscribers["auto_renew"].copy()

clean_subscribers["auto_renew"] = (
    old_auto.str.strip().str.lower().map({
        "y": "Yes",
        "yes": "Yes",
        "n": "No",
        "no": "No"
    })
)

print("Auto-renew values corrected:",
      (old_auto != clean_subscribers["auto_renew"]).sum())

# Replace impossible ages with missing values
invalid_age = (
    (clean_subscribers["age"] < 10) |
    (clean_subscribers["age"] > 100)
)

print("Invalid ages corrected:", invalid_age.sum())

clean_subscribers.loc[invalid_age, "age"] = np.nan

# Verify cleaned data
print("\n--- CLEAN SUBSCRIBERS ---")

print("Total subscribers:", len(clean_subscribers))

print("\nCity distribution:")
print(clean_subscribers["city"].value_counts())

print("\nAuto-renew distribution:")
print(clean_subscribers["auto_renew"].value_counts())

print("\nMissing age:",
      clean_subscribers["age"].isna().sum())

print("Missing payment mode:",
      clean_subscribers["payment_mode"].isna().sum())

print("Churned subscribers:",
      clean_subscribers["churned"].sum())

print("Churn rate:",
      round(clean_subscribers["churned"].mean() * 100, 2))

# Save clean subscriber data
Path("data/clean").mkdir(parents=True, exist_ok=True)

clean_subscribers.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

print("\nClean subscriber file saved successfully.")



# =====================================
# A4 - CLEAN RECHARGES
# =====================================

import shutil

# Remove duplicate rows
clean_recharges = recharges.drop_duplicates().copy()

print("\n--- CLEAN RECHARGES ---")

print("Duplicates removed:",
      len(recharges) - len(clean_recharges))

# Remove orphan recharge records
valid_ids = clean_subscribers["subscriber_id"]

orphan_mask = ~clean_recharges["subscriber_id"].isin(
    valid_ids
)

print("Orphan rows removed:", orphan_mask.sum())

clean_recharges = clean_recharges.loc[
    ~orphan_mask
].copy()

# Standardise recharge status
old_status = clean_recharges["status"].copy()

clean_recharges["status"] = old_status.str.lower()

print("Status values corrected:",
      (old_status != clean_recharges["status"]).sum())

# Convert recharge amounts into numbers
clean_recharges["amount_inr"] = pd.to_numeric(
    clean_recharges["amount_inr"],
    errors="coerce"
)

# Identify amounts requiring reconstruction
invalid_amount = clean_recharges["amount_inr"].isna()

print("Amounts rebuilt:", invalid_amount.sum())

# Obtain correct monthly recharge amounts
monthly_amounts = clean_subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Rebuild invalid amounts using subscriber records
clean_recharges.loc[invalid_amount, "amount_inr"] = (
    clean_recharges.loc[invalid_amount, "subscriber_id"]
    .map(monthly_amounts)
)

# Convert recharge dates
clean_recharges["recharge_date"] = pd.to_datetime(
    clean_recharges["recharge_date"]
)

print("Dates parsed:", len(clean_recharges))

# Verify the cleaned data
print("Total clean recharges:", len(clean_recharges))

print("\nStatus distribution:")
print(clean_recharges["status"].value_counts())

successful = clean_recharges[
    clean_recharges["status"] == "success"
]

print("\nTotal successful recharge amount:",
      successful["amount_inr"].sum())

# Save clean recharge data
clean_recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

# Copy plans without changing the original data
shutil.copyfile(
    "data/raw/plans.csv",
    "data/clean/plans.csv"
)

print("\nAll three clean CSV files saved successfully.")



# =====================================
# A5 - CREATE SQLITE DATABASE
# =====================================

import sqlite3

# Connect to SQLite database
with sqlite3.connect("data/tataplay.db") as conn:

    # Store subscribers table
    clean_subscribers.to_sql(
        "subscribers",
        conn,
        if_exists="replace",
        index=False
    )

    # Store recharges table
    clean_recharges.to_sql(
        "recharges",
        conn,
        if_exists="replace",
        index=False
    )

    # Store plans table
    plans.to_sql(
        "plans",
        conn,
        if_exists="replace",
        index=False
    )

    # Verify database tables
    print("\n--- SQLITE DATABASE ---")

    for table in ["subscribers", "recharges", "plans"]:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(table, ":", count, "rows")

    conn.commit()

print("\nSQLite database created successfully.")



# =====================================
# A5 - EXECUTE SQL QUERIES
# =====================================

with open("sql/queries.sql", encoding="utf-8") as f:
    queries = [
        q.strip()
        for q in f.read().split(";")
        if q.strip()
    ]

with sqlite3.connect("data/tataplay.db") as conn:

    # Q1 - Revenue by plan
    q1 = pd.read_sql_query(queries[0], conn)

    print("\n--- Q1: REVENUE BY PLAN ---")
    print(q1.to_string(index=False))

    # Cross-check Q1 using pandas
    revenue_check = (
        successful
        .merge(clean_subscribers, on="subscriber_id")
        .merge(plans, on="plan_id")
        .groupby("plan_name")["amount_inr"]
        .sum()
    )

    print("\nPandas Premium revenue:",
          revenue_check.loc["Premium"])

    assert revenue_check.loc["Premium"] == (
        q1.loc[
            q1["plan_name"] == "Premium",
            "total_revenue"
        ].iloc[0]
    )

    # Q2 - No successful recharge
    q2 = pd.read_sql_query(queries[1], conn)

    print("\n--- Q2: NO SUCCESSFUL RECHARGE ---")
    print("Total subscribers:", len(q2))
    print("Zero tenure subscribers:",
          (q2["tenure_months"] == 0).sum())

    # Q3 - City rankings
    q3 = pd.read_sql_query(queries[2], conn)

    print("\n--- Q3: CITY RANKINGS ---")

    print("\nRank 1 per city:")
    print(
        q3[q3["rank_value"] == 1]
        .groupby("city").size()
    )

    print("\nRow number 1 per city:")
    print(
        q3[q3["row_number_value"] == 1]
        .groupby("city").size()
    )

    print("\nKolkata first four rows:")
    print(
        q3[q3["city"] == "Kolkata"]
        .head(4).to_string(index=False)
    )

    # Q4 - Running total
    q4 = pd.read_sql_query(queries[3], conn)

    print("\n--- Q4: RUNNING TOTAL ---")
    print(q4.to_string(index=False))

    print("Total rows:", len(q4))
    print("Final running total:",
          q4["running_total"].iloc[-1])

print("\nALL FOUR SQL QUERIES COMPLETED.")


