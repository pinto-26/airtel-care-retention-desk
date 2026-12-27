
import json
from pathlib import Path

import pandas as pd

from guards import guard, RateLimiter


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


def evaluate_guards():
    tests = pd.read_csv(DATA / "guard_tests.csv", keep_default_na=False)

    results = []

    for _, row in tests.iterrows():
        test_id = row["test_id"]
        expected = str(row["expected"])
        actual = guard(str(row["text"]))

        results.append({
            "test_id": test_id,
            "expected": expected,
            "got": actual,
            "pass": expected == actual
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUTS / "guard_results.csv", index=False)

    return result_df


def evaluate_rate_limiter():
    limiter = RateLimiter(max_calls=10, window_seconds=60)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]

    results = []

    for timestamp in timestamps:
        actual = limiter.allow(timestamp)

        # Expected results for the supplied test sequence
        expected = timestamp not in [10, 11, 59]

        results.append({
            "timestamp": timestamp,
            "expected": expected,
            "got": actual,
            "pass": expected == actual
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        OUTPUTS / "rate_limit_results.csv",
        index=False
    )

    return result_df


def main():
    OUTPUTS.mkdir(exist_ok=True)

    guard_results = evaluate_guards()
    rate_results = evaluate_rate_limiter()

    print("\nGUARD RESULTS")
    print(guard_results.to_string(index=False))

    print("\nGUARD SUMMARY")
    print(f"Passed: {guard_results['pass'].sum()}/{len(guard_results)}")

    print("\nRATE LIMIT RESULTS")
    print(rate_results.to_string(index=False))

    print("\nRATE LIMIT SUMMARY")
    print(f"Passed: {rate_results['pass'].sum()}/{len(rate_results)}")

    summary = {
        "guard_tests_passed": int(guard_results["pass"].sum()),
        "guard_tests_total": len(guard_results),
        "rate_tests_passed": int(rate_results["pass"].sum()),
        "rate_tests_total": len(rate_results)
    }

    with open(
        OUTPUTS / "guard_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    main()
