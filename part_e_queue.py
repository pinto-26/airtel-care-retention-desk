
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


def load_queue_data():
    """Load, filter, and merge extraction, ticket, and churn data."""

    extractions = pd.read_csv(OUTPUTS / "extraction_results.csv")
    tickets = pd.read_csv(DATA / "clean" / "tickets.csv")
    churn = pd.read_csv(OUTPUTS / "churn_scores.csv")

    # Keep only successfully accepted extractions
    accepted = extractions[
        extractions["status"] == "accepted"
    ].copy()

    # Attach ticket details
    merged = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="left",
        validate="one_to_one"
    )

    # Attach subscriber churn risk
    merged = merged.merge(
        churn[["subscriber_id", "risk_band", "churn_probability"]],
        on="subscriber_id",
        how="left",
        validate="many_to_one"
    )

    # Convert timestamps into datetime values
    merged["created_at"] = pd.to_datetime(merged["created_at"])

    # Check that every accepted extraction was matched
    required = [
        "subscriber_id",
        "created_at",
        "risk_band",
        "churn_probability"
    ]

    if merged[required].isna().any().any():
        raise ValueError("Some accepted extractions have missing joined data.")

    return merged


def build_urgency_queue(data):
    """Sort tickets using urgency and creation time."""

    urgency_order = {
        "urgent": 0,
        "normal": 1,
        "low": 2
    }

    queue = data.copy()

    queue["urgency_rank"] = queue["urgency"].map(urgency_order)

    queue = queue.sort_values(
        by=["urgency_rank", "created_at", "ticket_id"],
        ascending=True
    )

    return queue.drop(columns=["urgency_rank"]).reset_index(drop=True)


def build_risk_aware_queue(data):
    """Sort tickets using urgency, risk, and creation time."""

    urgency_order = {
        "urgent": 0,
        "normal": 1,
        "low": 2
    }

    risk_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    queue = data.copy()

    queue["urgency_rank"] = queue["urgency"].map(urgency_order)
    queue["risk_rank"] = queue["risk_band"].map(risk_order)

    queue = queue.sort_values(
        by=[
            "urgency_rank",
            "risk_rank",
            "created_at",
            "ticket_id"
        ],
        ascending=True
    )

    return queue.drop(
        columns=["urgency_rank", "risk_rank"]
    ).reset_index(drop=True)


def evaluate_queue(queue, churn_data):
    """Evaluate churn among distinct subscribers in the first 25 tickets."""

    top_25 = queue.head(25)

    distinct_ids = top_25["subscriber_id"].drop_duplicates()

    subscriber_churn = churn_data[
        churn_data["subscriber_id"].isin(distinct_ids)
    ]

    queue_churn_rate = subscriber_churn["churned"].mean()

    return {
        "distinct_subscribers": len(distinct_ids),
        "churn_rate": float(queue_churn_rate)
    }

# Test the function
queue_data = load_queue_data()

print("\n--- MERGED QUEUE DATA ---")
print("Shape:", queue_data.shape)
print("Columns:", queue_data.columns.tolist())
print("\nRisk band distribution:")
print(queue_data["risk_band"].value_counts())
print("\nFirst 5 records:")
print(queue_data.head().to_string(index=False))

urgency_queue = build_urgency_queue(queue_data)
risk_queue = build_risk_aware_queue(queue_data)

print("\n--- URGENCY-ONLY QUEUE: TOP 5 ---")
print(
    urgency_queue[
        ["ticket_id", "urgency", "risk_band", "created_at"]
    ].head().to_string(index=False)
)

print("\n--- RISK-AWARE QUEUE: TOP 5 ---")
print(
    risk_queue[
        ["ticket_id", "urgency", "risk_band", "created_at"]
    ].head().to_string(index=False)
)
# Load actual subscriber churn outcomes
churn_data = pd.read_csv(
    OUTPUTS / "subscriber_features.csv"
)

# Calculate overall baseline churn rate
base_churn_rate = churn_data["churned"].mean()

# Evaluate both top-25 queues
urgency_results = evaluate_queue(
    urgency_queue,
    churn_data
)

risk_results = evaluate_queue(
    risk_queue,
    churn_data
)

# Calculate improvement over baseline
risk_aware_lift = (
    risk_results["churn_rate"] / base_churn_rate
)

print("\n--- QUEUE EVALUATION ---")
print(f"Base churn rate: {base_churn_rate:.4f}")

print("\nUrgency-only:")
print(urgency_results)

print("\nRisk-aware:")
print(risk_results)

print(f"\nRisk-aware lift: {risk_aware_lift:.2f}x")



import json


# Save the top 25 risk-aware tickets
priority_columns = [
    "ticket_id",
    "subscriber_id",
    "urgency",
    "issue_type",
    "risk_band",
    "churn_probability"
]

risk_queue.head(25)[priority_columns].to_csv(
    OUTPUTS / "priority_queue.csv",
    index=False
)


# Count low-risk tickets in the urgency-only top 25
urgency_only_low_band = int(
    (urgency_queue.head(25)["risk_band"] == "Low").sum()
)


# Prepare evaluation summary
evaluation = {
    "base_churn_rate": float(base_churn_rate),
    "urgency_only_distinct_subscribers": int(
        urgency_results["distinct_subscribers"]
    ),
    "urgency_only_churn_rate": float(
        urgency_results["churn_rate"]
    ),
    "risk_aware_distinct_subscribers": int(
        risk_results["distinct_subscribers"]
    ),
    "risk_aware_churn_rate": float(
        risk_results["churn_rate"]
    ),
    "risk_aware_lift": float(risk_aware_lift),
    "urgency_only_low_band_tickets": urgency_only_low_band
}


# Save evaluation JSON
with open(
    OUTPUTS / "queue_evaluation.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(evaluation, f, indent=4)


print("\n--- E5 OUTPUTS SAVED ---")
print("priority_queue.csv")
print("queue_evaluation.json")
print("\nEvaluation summary:")
print(json.dumps(evaluation, indent=4))



# FINAL E5 VALIDATION

saved_queue = pd.read_csv(OUTPUTS / "priority_queue.csv")

with open(
    OUTPUTS / "queue_evaluation.json",
    encoding="utf-8"
) as f:
    saved_evaluation = json.load(f)


# Check output size and columns
assert len(saved_queue) == 25
assert saved_queue.columns.tolist() == priority_columns

# Check first ticket
assert saved_queue.iloc[0]["ticket_id"] == "T0003"
assert saved_queue.iloc[0]["subscriber_id"] == "S0995"

# Check evaluation benchmarks
assert round(saved_evaluation["base_churn_rate"], 4) == 0.1386
assert saved_evaluation["urgency_only_distinct_subscribers"] == 25
assert round(saved_evaluation["urgency_only_churn_rate"], 4) == 0.12
assert saved_evaluation["risk_aware_distinct_subscribers"] == 23
assert round(saved_evaluation["risk_aware_churn_rate"], 4) == 0.6087
assert round(saved_evaluation["risk_aware_lift"], 2) == 4.39
assert saved_evaluation["urgency_only_low_band_tickets"] == 17

print("\nALL E5 VALIDATION CHECKS PASSED!")
