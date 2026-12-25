
import os

import pandas as pd


def is_missing(value):
    placeholders = ["", "na", "null", "none"]

    if isinstance(value, pd.Series):
        return (
            value.astype(str)
            .str.strip()
            .str.lower()
            .isin(placeholders)
        )

    return str(value).strip().lower() in placeholders

def audit_subscribers():
    # Read raw data without automatically converting placeholders to NaN.
    df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    results = []

    def add(check, value):
        results.append({
            "check": check,
            "value": int(value)
        })

    # 1. Total rows
    add("rows", len(df))

    # 2. Exact duplicate rows
    exact_duplicates = df.duplicated().sum()
    add("exact_duplicate_rows", exact_duplicates)

    # 3. Duplicate subscriber IDs after removing exact duplicates
    without_exact = df.drop_duplicates()
    key_duplicates = without_exact.duplicated(
        subset=["subscriber_id"]
    ).sum()
    add("key_duplicate_rows_after_exact", key_duplicates)

    # 4-7. Missing values
    add("missing_tenure_months", is_missing(df["tenure_months"]).sum())
    add("missing_monthly_charges_inr", is_missing(df["monthly_charges_inr"]).sum())
    add("missing_support_calls_30d", is_missing(df["support_calls_30d"]).sum())
    add("missing_plan_id", is_missing(df["plan_id"]).sum())

    # 8-9. Distinct raw values
    add("contract_distinct_raw", df["contract"].nunique())
    add("city_distinct_raw", df["city"].nunique())

    # Convert numeric columns safely for numerical checks.
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    # 10. Tenure outside the permitted range
    tenure_out = tenure.notna() & ~tenure.between(1, 72)
    add("tenure_out_of_range", tenure_out.sum())

    # 11. Monthly charges that are zero or negative
    charges_not_positive = charges.notna() & (charges <= 0)
    add("monthly_charges_not_positive", charges_not_positive.sum())

    # 12. Billing mismatches, only for valid tenure and positive charges
    valid_billing = (
        tenure.between(1, 72)
        & (charges > 0)
        & total.notna()
    )

    mismatch = valid_billing & (
        (total - tenure * charges).abs() > 0.01
    )
    add("billing_total_mismatch", mismatch.sum())

    # 13. Signup dates that pandas cannot parse
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )
    add("unparseable_signup_date", parsed_dates.isna().sum())

    # 14. Non-empty plan IDs absent from plans.csv
    known_plans = set(plans["plan_id"].str.strip())

    nonempty_plan = ~is_missing(df["plan_id"])
    unknown_plans = (
        nonempty_plan
        & ~df["plan_id"].str.strip().isin(known_plans)
    )
    add("unknown_plan_id", unknown_plans.sum())

    # Save the audit report
    os.makedirs("outputs", exist_ok=True)

    report = pd.DataFrame(results)
    report.to_csv("outputs/audit_report.csv", index=False)

    print("Subscriber audit completed.")
    print(report.to_string(index=False))
    print("Report saved to outputs/audit_report.csv")


def normalize_subscribers(df):
    """Normalize text fields and remove duplicate records."""

    df = df.copy()

    # Trim whitespace and collapse repeated spaces.
    for column in df.columns:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # Convert missing placeholders to empty strings.
    for column in df.columns:
        if column != "cancellation_reason":
            df[column] = df[column].apply(
                lambda x: "" if is_missing(x) else x
            )

    # Normalize names.
    df["name"] = df["name"].str.title()

    # Keep only digits in phone numbers, using the last 10.
    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    # Normalize contracts.
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )

    # Normalize cities.
    df["city"] = df["city"].str.title()

    # Remove exact duplicate rows.
    exact_duplicates = df.duplicated().sum()
    df = df.drop_duplicates().copy()

    # Keep the latest record for repeated subscriber IDs.
    df["_original_order"] = range(len(df))

    df["_updated_sort"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    df = df.sort_values(
        ["_updated_sort", "_original_order"]
    )

    stale_duplicates = df.duplicated(
        subset=["subscriber_id"],
        keep="last"
    ).sum()

    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    )

    df = df.drop(
        columns=["_original_order", "_updated_sort"]
    )

    return df.reset_index(drop=True), int(exact_duplicates), int(stale_duplicates)

def validate_and_convert(df, plans):
    """Reject invalid plans and convert numeric columns."""

    df = df.copy()

    known_plans = set(plans["plan_id"].astype(str).str.strip())

    rejected = []

    for _, row in df.iterrows():
        plan_id = row["plan_id"].strip()

        if plan_id.lower() in ["", "na", "null", "none"]:
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "missing_plan_id"
            })

        elif plan_id not in known_plans:
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "unknown_plan_id"
            })

    # Remove subscribers with missing or unknown plans.
    invalid_plan = (
    df["plan_id"].str.strip().str.lower().isin(
        ["", "na", "null", "none"]
    )
    | ~df["plan_id"].str.strip().isin(known_plans)
)

    df = df.loc[~invalid_plan].copy()

    # Convert numeric columns safely.
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Invalid tenure becomes missing.
    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = float("nan")

    # Non-positive monthly charges become missing.
    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = float("nan")

    return df, rejected

def impute_missing_values(df):
    """Impute missing numeric values and record imputation flags."""

    df = df.copy()

    # Create flags before filling missing values.
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    # Fill tenure using the overall median.
    tenure_median = df["tenure_months"].median()
    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)

    # Fill support calls using the overall median.
    support_median = df["support_calls_30d"].median()
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)

    # Fill monthly charges using the median within each plan.
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")

    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    return df

def add_quality_flags(df):
    """Flag billing mismatches and invalid signup dates."""

    df = df.copy()

    # Check billing only when tenure and charges were not imputed.
    valid_billing = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
        & df["total_billed_inr"].notna()
    )

    expected_billing = (
        df["tenure_months"] * df["monthly_charges_inr"]
    )

    df["billing_mismatch"] = (
        valid_billing
        & (
            (df["total_billed_inr"] - expected_billing).abs() > 0.01
        )
    )

    # Parse signup dates.
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    # Record invalid dates before replacing them.
    df["signup_date_invalid"] = parsed_dates.isna()

    # Store valid dates in YYYY-MM-DD format.
    df["signup_date"] = parsed_dates.dt.strftime(
        "%Y-%m-%d"
    ).fillna("")

    return df



def clean_subscribers():
    """Run the complete subscriber cleaning pipeline."""

    # Read source files without losing missing-value placeholders.
    raw = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    # Step 1: Normalize text and remove duplicates.
    df, exact_dropped, stale_dropped = normalize_subscribers(raw)

    # Step 2: Validate plans and convert numeric columns.
    df, rejected = validate_and_convert(df, plans)

    # Step 3: Impute missing numeric values.
    df = impute_missing_values(df)

    # Step 4: Add data-quality flags.
    df = add_quality_flags(df)

    # Step 5: Sort by subscriber ID.
    df = df.sort_values("subscriber_id").reset_index(drop=True)

    # Integer columns must be stored as integers.
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in integer_columns:
        df[column] = df[column].astype(int)

    # Exact required output column order.
    output_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df = df[output_columns]

    # Save the cleaned subscriber data.
    os.makedirs("data/clean", exist_ok=True)

    df.to_csv(
        "data/clean/subscribers.csv",
        index=False
    )

    return df, rejected, exact_dropped, stale_dropped


if __name__ == "__main__":
    audit_subscribers()

    df, rejected, exact_dropped, stale_dropped = clean_subscribers()

    print("\nCleaning completed.")
    print("Subscribers:", len(df))
    print("Rejected subscribers:", len(rejected))
    print("Exact duplicates dropped:", exact_dropped)
    print("Stale duplicates dropped:", stale_dropped)
    print("\nFirst 5 cleaned records:")
    print(df.head())