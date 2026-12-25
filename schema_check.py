
import pandas as pd


SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": [
            "P01", "P02", "P03", "P04",
            "P05", "P06", "P07", "P08"
        ]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": [
            "month-to-month",
            "one-year",
            "two-year"
        ]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


def is_missing(value):
    return str(value).strip().lower() in {
        "", "na", "null", "none"
    }


def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = record.get(field, "")

        # Required-field check
        if is_missing(value):
            if rules.get("required", False):
                violations.append((field, "required"))
            continue

        # Type check
        expected_type = rules["type"]

        try:
            if expected_type == "int":
                converted = int(value)
            elif expected_type == "float":
                converted = float(value)
            else:
                converted = str(value)

        except (ValueError, TypeError):
            violations.append((field, "type"))
            continue

        # Minimum check
        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))

        # Maximum check
        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))

        # Allowed-values check
        if (
            "allowed" in rules
            and converted not in rules["allowed"]
        ):
            violations.append((field, "allowed"))

    return violations



import os
from collections import Counter

def validate_dataset(csv_path, stage):
    df = pd.read_csv(
        csv_path,
        dtype=str,
        keep_default_na=False
    )

    violations = Counter()
    rows_with_violations = 0

    for _, row in df.iterrows():
        record_violations = validate_record(
            row.to_dict(),
            SCHEMA
        )

        if record_violations:
            rows_with_violations += 1

        violations.update(record_violations)

    results = []

    for (field, rule), count in sorted(violations.items()):
        results.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    results.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })

    return results


def generate_validation_report():
    results = []

    # Validate raw subscriber data.
    results.extend(
        validate_dataset(
            "data/raw_subscribers.csv",
            "raw"
        )
    )

    # Validate cleaned data if it has been generated.
    clean_path = "data/clean/subscribers.csv"

    if os.path.exists(clean_path):
        results.extend(
            validate_dataset(clean_path, "clean")
        )

    report = pd.DataFrame(
        results,
        columns=["stage", "field", "rule", "violations"]
    )

    os.makedirs("outputs", exist_ok=True)

    report.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    print("Validation report generated.")
    print(report.to_string(index=False))
    print("\nSaved to outputs/validation_report.csv")


if __name__ == "__main__":
    generate_validation_report()
