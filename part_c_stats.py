
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent

tickets = pd.read_csv(BASE_DIR / "data" / "clean" / "tickets.csv")
agents = pd.read_csv(BASE_DIR / "data" / "agents.csv")

closed = tickets.dropna(subset=["resolution_hours"]).copy()
values = closed["resolution_hours"].astype(float)

print("Part C data loaded successfully")
print("Closed tickets:", len(closed))
print("Agents:", len(agents))
print("Mean resolution time:", round(values.mean(), 2))


# PART C1: DESCRIPTIVE STATISTICS

descriptives = pd.DataFrame([
    ("n", values.count()),
    ("mean", values.mean()),
    ("median", values.median()),
    ("std_sample", values.std(ddof=1)),
    ("std_population", values.std(ddof=0)),
    ("skew", values.skew()),
    ("q1", values.quantile(0.25)),
    ("q3", values.quantile(0.75)),
], columns=["metric", "value"])

descriptives.to_csv(
    BASE_DIR / "outputs" / "descriptives.csv",
    index=False
)

print("\nDescriptive statistics:")
print(descriptives.to_string(index=False))

# PART C2: OUTLIER DETECTION

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

outlier_results = []

for multiplier in [1.0, 1.5, 3.0]:
    upper_fence = q3 + multiplier * iqr
    count = (values > upper_fence).sum()

    outlier_results.append(
        ("IQR", multiplier, int(count))
    )

population_std = values.std(ddof=0)
z_scores = (values - values.mean()) / population_std

z_count = (z_scores.abs() > 3).sum()

outlier_results.append(("z_score", 3.0, int(z_count)))

outliers = pd.DataFrame(
    outlier_results,
    columns=["method", "parameter", "count"]
)

outliers.to_csv(
    BASE_DIR / "outputs" / "outliers.csv",
    index=False
)

print("\nOutlier results:")
print(outliers.to_string(index=False))

# PART C3: SAMPLING METHODS

population_mean = values.mean()
population_city_share = closed["city"].value_counts(normalize=True)

# 1. Simple random sampling
srs = closed.sample(n=400, random_state=7)

# 2. Stratified sampling by city
stratified = (
    closed.groupby("city", group_keys=False)
    .sample(frac=400 / len(closed), random_state=7)
)

# 3. Convenience sampling
convenience = (
    closed.sort_values(["city", "ticket_id"])
    .head(400)
)

def evaluate_sample(sample, method):
    sample_mean = sample["resolution_hours"].mean()
    sample_city_share = sample["city"].value_counts(normalize=True)

    all_cities = population_city_share.index.union(
        sample_city_share.index
    )

    city_tvd = 0.5 * sum(
        abs(
            sample_city_share.get(city, 0)
            - population_city_share.get(city, 0)
        )
        for city in all_cities
    )

    return {
        "method": method,
        "n": len(sample),
        "mean_error": abs(sample_mean - population_mean),
        "city_tvd": city_tvd
    }


sampling = pd.DataFrame([
    evaluate_sample(srs, "srs"),
    evaluate_sample(stratified, "stratified"),
    evaluate_sample(convenience, "convenience")
])

sampling.to_csv(
    BASE_DIR / "outputs" / "sampling.csv",
    index=False
)

print("\nSampling results:")
print(sampling.to_string(index=False))



# PART C4: CENTRAL LIMIT THEOREM

rng = np.random.default_rng(42)

sample_means = []

for _ in range(500):
    sample = rng.choice(values.to_numpy(), size=50, replace=True)
    sample_means.append(sample.mean())

empirical_sd = np.std(sample_means, ddof=0)
theoretical_se = values.std(ddof=0) / np.sqrt(50)

clt_results = {
    "empirical_sd_of_means": float(empirical_sd),
    "theoretical_se": float(theoretical_se),
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(pd.Series(sample_means).skew()),
    "skew_of_population": float(values.skew())
}

import json

with open(BASE_DIR / "outputs" / "clt.json", "w") as file:
    json.dump(clt_results, file, indent=4)

print("\nCLT results:")
print(json.dumps(clt_results, indent=4))

# PART C5: HYPOTHESIS TESTING

test_results = []

# T1: One-sample t-test
t_stat, p_value = stats.ttest_1samp(values, popmean=24)

test_results.append({
    "test_id": "T1",
    "description": "One-sample test: mean resolution time equals 24 hours",
    "statistic": float(t_stat),
    "df": len(values) - 1,
    "p_value": float(p_value),
    "decision": (
        "reject_H0" if p_value < 0.05
        else "fail_to_reject_H0"
    )
})

print("\nT1 result:")
print(test_results[-1])

# T2: Weekday vs Weekend two-sample test

closed["created_at"] = pd.to_datetime(closed["created_at"])

weekday = closed.loc[
    closed["created_at"].dt.day_of_week < 5,
    "resolution_hours"
]

weekend = closed.loc[
    closed["created_at"].dt.day_of_week >= 5,
    "resolution_hours"
]

n1, n2 = len(weekday), len(weekend)
mean1, mean2 = weekday.mean(), weekend.mean()
var1, var2 = weekday.var(ddof=1), weekend.var(ddof=1)

t_stat = (mean1 - mean2) / np.sqrt(
    var1 / n1 + var2 / n2
)

df = n1 + n2 - 2
p_value = 2 * stats.t.sf(abs(t_stat), df)

test_results.append({
    "test_id": "T2",
    "description": "Weekday vs weekend mean resolution time",
    "statistic": float(t_stat),
    "df": df,
    "p_value": float(p_value),
    "decision": (
        "reject_H0" if p_value < 0.05
        else "fail_to_reject_H0"
    )
})

print("\nT2 result:")
print(test_results[-1])




# T3: Paired t-test for agents

differences = agents["hours_before"] - agents["hours_after"]

t_stat, p_value = stats.ttest_1samp(
    differences,
    popmean=0
)

test_results.append({
    "test_id": "T3",
    "description": "Paired test: agent hours before vs after",
    "statistic": float(t_stat),
    "df": len(differences) - 1,
    "p_value": float(p_value),
    "decision": (
        "reject_H0" if p_value < 0.05
        else "fail_to_reject_H0"
    )
})

print("\nT3 result:")
print(test_results[-1])



# T4: One-way ANOVA across four metro cities

metro_cities = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

city_groups = [
    closed.loc[
        closed["city"] == city,
        "resolution_hours"
    ].dropna()
    for city in metro_cities
]

f_stat, p_value = stats.f_oneway(*city_groups)

test_results.append({
    "test_id": "T4",
    "description": "One-way ANOVA: resolution time across four metro cities",
    "statistic": float(f_stat),
    "df": 3,
    "p_value": float(p_value),
    "decision": (
        "reject_H0" if p_value < 0.05
        else "fail_to_reject_H0"
    )
})

print("\nT4 result:")
print(test_results[-1])



# T5: Chi-square test of independence

metro_tickets = closed[
    closed["city"].isin(metro_cities)
]

contingency_table = pd.crosstab(
    metro_tickets["city"],
    metro_tickets["channel"]
)

chi2_stat, p_value, df, expected = stats.chi2_contingency(
    contingency_table
)

test_results.append({
    "test_id": "T5",
    "description": "Chi-square: city vs ticket channel independence",
    "statistic": float(chi2_stat),
    "df": int(df),
    "p_value": float(p_value),
    "decision": (
        "reject_H0" if p_value < 0.05
        else "fail_to_reject_H0"
    )
})

print("\nT5 result:")
print(test_results[-1])


# Save all hypothesis test results

hypothesis_tests = pd.DataFrame(test_results)

hypothesis_tests.to_csv(
    BASE_DIR / "outputs" / "hypothesis_tests.csv",
    index=False
)

print("\nAll hypothesis tests:")
print(hypothesis_tests.to_string(index=False))



# PART C6: 95% CONFIDENCE INTERVALS

confidence_results = []

for city in metro_cities:
    city_values = closed.loc[
        closed["city"] == city,
        "resolution_hours"
    ].dropna()

    n = len(city_values)
    mean = city_values.mean()
    sample_std = city_values.std(ddof=1)

    standard_error = sample_std / np.sqrt(n)

    critical_value = stats.t.ppf(
        0.975,
        df=n - 1
    )

    margin_of_error = critical_value * standard_error

    confidence_results.append({
        "city": city,
        "n": n,
        "mean": mean,
        "ci_low": mean - margin_of_error,
        "ci_high": mean + margin_of_error
    })

confidence_intervals = pd.DataFrame(confidence_results)

confidence_intervals.to_csv(
    BASE_DIR / "outputs" / "confidence_intervals.csv",
    index=False
)

print("\n95% Confidence Intervals:")
print(confidence_intervals.to_string(index=False))



# PART C7: TYPE I AND TYPE II ERROR SIMULATION

error_results = []

scenarios = [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]

for true_mean, sample_size in scenarios:
    # Shift the population to the required true mean
    shifted_population = (
        values.to_numpy() + (true_mean - values.mean())
    )

    # Fresh random generator for each scenario
    rng = np.random.default_rng(11)

    critical_value = stats.t.ppf(
        0.975,
        df=sample_size - 1
    )

    rejected = 0

    # Run 2,000 simulated studies
    for _ in range(2000):
        sample = rng.choice(
            shifted_population,
            size=sample_size,
            replace=True
        )

        sample_mean = sample.mean()
        sample_std = sample.std(ddof=1)

        standard_error = sample_std / np.sqrt(sample_size)

        t_statistic = (sample_mean - 24) / standard_error

        if abs(t_statistic) > critical_value:
            rejected += 1

    rejection_rate = rejected / 2000

    error_results.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })

error_rates = pd.DataFrame(error_results)

error_rates.to_csv(
    BASE_DIR / "outputs" / "error_rates.csv",
    index=False
)

print("\nType I and Type II Error Simulation:")
print(error_rates.to_string(index=False))
