import hashlib
import json
import os

import pandas as pd
from part_a_clean import normalize_subscribers, validate_and_convert

def calculate_file_hash(file_path):
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def save_clean_log(log_data):
    """Save cleaning statistics as a JSON file."""

    os.makedirs("outputs", exist_ok=True)

    with open(
        "outputs/clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            log_data,
            file,
            indent=4
        )

    print("Cleaning log saved.")


def build_clean_log(
    exact_dropped,
    stale_dropped,
    rejected_subscribers,
    subscribers,
    tickets,
    usage,
    rejected_tickets,
    rejected_usage,
    sha256_run1,
    sha256_run2
):
    """Build the complete cleaning statistics log."""

    log_data = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected_subscribers),

        "imputed_tenure_months": int(
            subscribers["tenure_months_imputed"].sum()
        ),
        "imputed_monthly_charges_inr": int(
            subscribers["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            subscribers["support_calls_30d_imputed"].sum()
        ),

        "billing_mismatch_flagged": int(
            subscribers["billing_mismatch"].sum()
        ),
        "signup_date_invalid_flagged": int(
            subscribers["signup_date_invalid"].sum()
        ),

        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),

        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),

        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2
    }

    return log_data


def run_subscriber_cleaning():
    """Run subscriber cleaning and return the output hash."""

    from part_a_clean import clean_subscribers

    clean_subscribers()

    return calculate_file_hash(
        "data/clean/subscribers.csv"
    )


def load_clean_subscribers():
    """Load IDs of subscribers that passed cleaning."""

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    return set(subscribers["subscriber_id"])


def load_tickets():
    """Load the original ticket records."""

    with open(
        "data/ticket_store.json",
        "r",
        encoding="utf-8"
    ) as file:
        tickets = json.load(file)

    return pd.DataFrame(tickets)


def clean_tickets(valid_subscribers):
    """Remove tickets belonging to rejected subscribers."""

    tickets = load_tickets()

    # Identify tickets whose subscriber does not exist
    invalid_mask = ~tickets["subscriber_id"].isin(valid_subscribers)

    rejected = tickets.loc[invalid_mask].copy()

    # Keep tickets belonging to valid subscribers
    clean = tickets.loc[~invalid_mask].copy()

    print("Original tickets:", len(tickets))
    print("Rejected tickets:", len(rejected))
    print("Remaining tickets:", len(clean))

    return clean, rejected

def process_ticket_fields(tickets):
    """Clean ticket dates and resolution hours."""

    tickets = tickets.copy()

    # Convert created_at into proper datetime values
    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"],
        errors="coerce"
    )

    # Convert resolution hours into numeric values
    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"],
        errors="coerce"
    )

    # Open tickets must have empty resolution hours
    open_mask = tickets["resolution_hours"].isna()

    tickets.loc[open_mask, "resolution_hours"] = float("nan")

    # Sort tickets by ticket ID
    tickets = tickets.sort_values(
        "ticket_id"
    ).reset_index(drop=True)

    return tickets
def clean_monthly_usage(valid_subscribers):
    """Remove usage records belonging to invalid subscribers."""

    usage = pd.read_csv(
        "data/monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    # Identify records with unknown subscriber IDs
    invalid_mask = ~usage["subscriber_id"].isin(valid_subscribers)

    rejected = usage.loc[invalid_mask].copy()

    # Keep only valid subscriber records
    clean = usage.loc[~invalid_mask].copy()

    # Sort by subscriber ID and month
    clean = clean.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    print("Original usage rows:", len(usage))
    print("Rejected usage rows:", len(rejected))
    print("Remaining usage rows:", len(clean))

    return clean, rejected
def build_rejected_rows(
    rejected_subscribers,
    rejected_tickets,
    rejected_usage
):
    """Combine all rejected records into one report."""

    results = []

    # Rejected subscribers
    for row in rejected_subscribers:
        results.append({
            "entity": row["entity"],
            "record_id": row["record_id"],
            "reason": row["reason"]
        })

    # Rejected tickets
    for _, row in rejected_tickets.iterrows():
        results.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        })

    # Rejected monthly usage records
    for _, row in rejected_usage.iterrows():
        results.append({
            "entity": "monthly_usage",
            "record_id": (
                f'{row["subscriber_id"]}|{row["month"]}'
            ),
            "reason": "orphan_subscriber"
        })

    report = pd.DataFrame(
        results,
        columns=["entity", "record_id", "reason"]
    )

    return report



def save_clean_datasets(subscribers, tickets, usage, rejected):
    """Save all cleaned datasets and rejected records."""

    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Save cleaned datasets
    subscribers.to_csv(
        "data/clean/subscribers.csv",
        index=False
    )

    tickets.to_csv(
        "data/clean/tickets.csv",
        index=False
    )

    usage.to_csv(
        "data/clean/monthly_usage.csv",
        index=False
    )

    # Save rejected records
    rejected.to_csv(
        "outputs/rejected_rows.csv",
        index=False
    )

    print("Cleaned datasets and rejected records saved.")


def run_related_cleaning():
    from part_a_clean import clean_subscribers

    subscribers, rejected_subscribers, exact_dropped, stale_dropped = (
        clean_subscribers()


    )


def run_related_cleaning():
    from part_a_clean import clean_subscribers

    # Step 1: First subscriber cleaning run
    subscribers, rejected_subscribers, exact_dropped, stale_dropped = (
        clean_subscribers()
    )

    sha256_run1 = calculate_file_hash(
        "data/clean/subscribers.csv"
    )

    # Step 2: Second subscriber cleaning run
    subscribers, rejected_subscribers, exact_dropped, stale_dropped = (
        clean_subscribers()
    )

    sha256_run2 = calculate_file_hash(
        "data/clean/subscribers.csv"
    )

    print("First run hash:", sha256_run1)
    print("Second run hash:", sha256_run2)
    print("Hashes match:", sha256_run1 == sha256_run2)

    # Step 3: Load valid subscriber IDs
    valid_subscribers = load_clean_subscribers()

    # Step 4: Clean tickets
    clean_tickets_df, rejected_tickets = clean_tickets(
        valid_subscribers
    )

    clean_tickets_df = process_ticket_fields(
        clean_tickets_df
    )

    # Step 5: Clean monthly usage
    clean_usage, rejected_usage = clean_monthly_usage(
        valid_subscribers
    )

    # Step 6: Build combined rejection report
    rejected = build_rejected_rows(
        rejected_subscribers,
        rejected_tickets,
        rejected_usage
    )

    # Step 7: Save cleaned datasets
    save_clean_datasets(
        subscribers,
        clean_tickets_df,
        clean_usage,
        rejected
    )

    # Step 8: Build cleaning statistics
    log_data = build_clean_log(
        exact_dropped,
        stale_dropped,
        rejected_subscribers,
        subscribers,
        clean_tickets_df,
        clean_usage,
        rejected_tickets,
        rejected_usage,
        sha256_run1,
        sha256_run2
    )

    # Step 9: Save cleaning log
    save_clean_log(log_data)


if __name__ == "__main__":
    run_related_cleaning()
