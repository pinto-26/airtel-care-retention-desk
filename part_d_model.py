
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from imblearn.over_sampling import SMOTE


# ============================================================
# PART D: CHURN MODEL, LEAKAGE, IMBALANCE AND OUTREACH
# ============================================================

RANDOM_STATE = 42
BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"
OUTPUT.mkdir(exist_ok=True)

DATA_PATH = OUTPUT / "subscriber_features.csv"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

CATEGORICAL_FEATURES = ["line", "contract"]

LEAK_FEATURES = [
    "retention_offer_declined",
    "cancellation_reason",
]

TARGET = "churned"


def save_json(filename, data):
    path = OUTPUT / filename
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
    print(f"Saved {path}")


def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def evaluate_model(model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


# ------------------------------------------------------------
# D0: LOAD AND PREPARE DATA
# ------------------------------------------------------------

print("\nPART D: CHURN MODEL")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
df["autopay"] = df["autopay"].map({
    "Yes": 1,
    "No": 0
})

print("Rows loaded:", len(df))
print("Actual churners:", int(df[TARGET].sum()))

# Preserve original row order.
y = df[TARGET].astype(int)

# Empty ticket counts mean zero tickets.
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = (
    df["high_priority_tickets"].fillna(0)
)

# Encode categorical features before splitting.
X = pd.get_dummies(
    df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
    columns=CATEGORICAL_FEATURES,
    drop_first=True,
).astype(float)

feature_names = X.columns.tolist()

print("Model feature count:", len(feature_names))
print("Feature columns:", feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# ------------------------------------------------------------
# D1: SPLIT AND LAZY BASELINE
# ------------------------------------------------------------

lazy_predictions = np.zeros(len(y_test), dtype=int)

baseline = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": round(
        accuracy_score(y_test, lazy_predictions), 4
    ),
    "lazy_recall": recall_score(
        y_test, lazy_predictions, zero_division=0
    ),
}

print("\nD1: SPLIT AND BASELINE")
print(json.dumps(baseline, indent=4))


# ------------------------------------------------------------
# D2: LEAKAGE SCAN
# ------------------------------------------------------------

print("\nD2: LEAKAGE SCAN")

leak_scan_data = df[NUMERIC_FEATURES].copy()
leak_scan_data["avg_resolution_hours"] = (
    leak_scan_data["avg_resolution_hours"].fillna(
        leak_scan_data["avg_resolution_hours"].median()
    )
)

leak_scan_data["retention_offer_declined"] = (
    df["retention_offer_declined"].fillna(0).astype(float)
)

leak_scan_data["cancellation_reason"] = (
    df["cancellation_reason"].notna().astype(int)
)

leak_rows = []

for feature in NUMERIC_FEATURES + LEAK_FEATURES:
    values = leak_scan_data[feature].astype(float)

    auc = roc_auc_score(y, values)
    direction_free_auc = max(auc, 1 - auc)

    leak_rows.append({
        "feature": feature,
        "single_feature_auc": direction_free_auc,
        "flagged": direction_free_auc >= 0.90,
    })

leak_scan = pd.DataFrame(leak_rows)
leak_scan.to_csv(OUTPUT / "leakage_scan.csv", index=False)

print(leak_scan.to_string(index=False))


# Compare clean and leaked logistic regression models.
leak_X = X.copy()

leak_X["retention_offer_declined"] = (
    df["retention_offer_declined"].fillna(0).astype(float)
)

leak_X["cancellation_reason"] = (
    df["cancellation_reason"].notna().astype(float)
)

leak_X_train = leak_X.loc[X_train.index]
leak_X_test = leak_X.loc[X_test.index]

leak_comparison = []

for variant, train_data, test_data in [
    ("clean", X_train, X_test),
    ("with_leaks", leak_X_train, leak_X_test),
]:
    pipeline = make_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    )

    pipeline.fit(train_data, y_train)

    probabilities = pipeline.predict_proba(test_data)[:, 1]
    auc = roc_auc_score(y_test, probabilities)

    coefficients = np.abs(
        pipeline.named_steps["model"].coef_[0]
    )

    largest = float(coefficients.max())
    remaining = coefficients[coefficients != coefficients.max()]

    median_other = float(np.median(remaining))

    leak_comparison.append({
        "variant": variant,
        "test_auc": auc,
        "largest_abs_coefficient": largest,
        "median_abs_other_coefficients": median_other,
    })

leak_comparison_df = pd.DataFrame(leak_comparison)
leak_comparison_df.to_csv(
    OUTPUT / "leakage_model_comparison.csv", index=False
)

print("\nLeakage model comparison:")
print(leak_comparison_df.to_string(index=False))


# ------------------------------------------------------------
# D3: COMPARE 16 MODEL CONFIGURATIONS
# ------------------------------------------------------------

print("\nD3: MODEL COMPARISON")

models = {
    "lr": LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE
    ),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),
    "knn_k7_manhattan": KNeighborsClassifier(
        n_neighbors=7, p=1
    ),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy", random_state=RANDOM_STATE
    ),
    "dt_gini": DecisionTreeClassifier(
        criterion="gini", random_state=RANDOM_STATE
    ),
    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=RANDOM_STATE,
    ),

    "rf_10": RandomForestClassifier(
        n_estimators=10, random_state=RANDOM_STATE
    ),
    "rf_20": RandomForestClassifier(
        n_estimators=20, random_state=RANDOM_STATE
    ),
    "rf_50": RandomForestClassifier(
        n_estimators=50, random_state=RANDOM_STATE
    ),
    "rf_100": RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE
    ),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=100,
        random_state=RANDOM_STATE,
    ),
    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5,
        max_depth=3,
        n_estimators=100,
        random_state=RANDOM_STATE,
    ),
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

scoring = ["f1", "roc_auc", "accuracy"]

model_rows = []

for name, estimator in models.items():
    print("Evaluating:", name)

    pipeline = make_pipeline(clone(estimator))

    result = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1,
    )

    auc_mean = result["test_roc_auc"].mean()
    auc_std = result["test_roc_auc"].std(ddof=1)

    model_rows.append({
        "model": name,
        "cv_f1_mean": result["test_f1"].mean(),
        "cv_f1_std": result["test_f1"].std(ddof=1),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": result["test_accuracy"].mean(),
        "train_accuracy_mean": result["train_accuracy"].mean(),
        "fit_seconds_mean": result["fit_time"].mean(),
    })

model_comparison = pd.DataFrame(model_rows)
model_comparison.to_csv(
    OUTPUT / "model_comparison.csv", index=False
)

print("\nModel comparison:")
print(
    model_comparison.sort_values(
        "cv_auc_mean", ascending=False
    ).to_string(index=False)
)


# ------------------------------------------------------------
# D4: CLASS IMBALANCE
# ------------------------------------------------------------

print("\nD4: CLASS IMBALANCE")

imbalance_rows = []

# No correction and class-weighted models.
for strategy, model in [
    (
        "none",
        LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
    ),
    (
        "class_weight_balanced",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    ),
]:
    pipeline = make_pipeline(model)
    pipeline.fit(X_train, y_train)

    scores = evaluate_model(pipeline, X_test, y_test)
    scores["strategy"] = strategy
    imbalance_rows.append(scores)


# SMOTE: fit imputer and scaler on training rows only.
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

smote = SMOTE(random_state=RANDOM_STATE)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled, y_train
)

smote_model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE,
)

smote_model.fit(X_train_smote, y_train_smote)

smote_probabilities = smote_model.predict_proba(
    X_test_scaled
)[:, 1]

smote_predictions = (smote_probabilities >= 0.5).astype(int)

smote_scores = {
    "strategy": "smote",
    "accuracy": accuracy_score(y_test, smote_predictions),
    "precision": precision_score(
        y_test, smote_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, smote_predictions, zero_division=0
    ),
    "f1": f1_score(y_test, smote_predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, smote_probabilities),
}

imbalance_rows.append(smote_scores)

imbalance_df = pd.DataFrame(imbalance_rows)[
    ["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]
]

imbalance_df.to_csv(
    OUTPUT / "imbalance_comparison.csv", index=False
)

baseline.update({
    "smote_train_rows": int(len(y_train_smote)),
    "smote_train_churners": int(y_train_smote.sum()),
})

save_json("split_and_baseline.json", baseline)

print("\nImbalance comparison:")
print(imbalance_df.to_string(index=False))


# ------------------------------------------------------------
# D5: FINANCIAL OUTREACH THRESHOLD
# ------------------------------------------------------------

print("\nD5: OUTREACH THRESHOLD")

plain_lr = make_pipeline(
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
)

plain_lr.fit(X_train, y_train)

test_probabilities = plain_lr.predict_proba(X_test)[:, 1]

threshold_rows = []

for threshold in np.round(np.arange(0.10, 0.701, 0.05), 2):
    predictions = (
        test_probabilities >= threshold
    ).astype(int)

    tp = int(((predictions == 1) & (y_test.to_numpy() == 1)).sum())
    fp = int(((predictions == 1) & (y_test.to_numpy() == 0)).sum())
    fn = int(((predictions == 0) & (y_test.to_numpy() == 1)).sum())

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(y_test, predictions, zero_division=0)

    net_value = tp * 0.35 * 4800 - (tp + fp) * 500

    threshold_rows.append({
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": net_value,
    })

threshold_df = pd.DataFrame(threshold_rows)
threshold_df.to_csv(
    OUTPUT / "threshold_table.csv", index=False
)

# Net value maximum. In a tie, use the higher threshold.
best_net = threshold_df.sort_values(
    ["net_value_inr", "threshold"],
    ascending=[False, False],
).iloc[0]

# F1 maximum. In a tie, use the lower threshold.
best_f1 = threshold_df.sort_values(
    ["f1", "threshold"],
    ascending=[False, True],
).iloc[0]

chosen_threshold = {
    "threshold": float(best_net["threshold"]),
    "net_value_inr": float(best_net["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1["threshold"]),
    "net_value_at_f1_optimal_inr": float(
        best_f1["net_value_inr"]
    ),
}

save_json("chosen_threshold.json", chosen_threshold)

# Doubled contact cost.
threshold_df["net_value_cost_1000"] = (
    threshold_df["tp"] * 0.35 * 4800
    - (threshold_df["tp"] + threshold_df["fp"]) * 1000
)

best_double_cost = threshold_df.loc[
    threshold_df["net_value_cost_1000"].idxmax()
]

print("\nThreshold table:")
print(threshold_df.to_string(index=False))

print("\nChosen threshold:")
print(json.dumps(chosen_threshold, indent=4))

print(
    "\nBest threshold with doubled contact cost:",
    float(best_double_cost["threshold"]),
)
print(
    "Net value with doubled contact cost:",
    float(best_double_cost["net_value_cost_1000"]),
)


# ------------------------------------------------------------
# D6: COEFFICIENTS
# ------------------------------------------------------------

print("\nD6: LOGISTIC REGRESSION COEFFICIENTS")

coefficients = plain_lr.named_steps["model"].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
})

coefficient_df.to_csv(
    OUTPUT / "lr_coefficients.csv", index=False
)

print(coefficient_df.to_string(index=False))


# ------------------------------------------------------------
# D7: OUT-OF-FOLD CHURN SCORES FOR EVERY SUBSCRIBER
# ------------------------------------------------------------

print("\nD7: OUT-OF-FOLD CHURN SCORES")

oof_pipeline = make_pipeline(
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
)

oof_probabilities = cross_val_predict(
    oof_pipeline,
    X,
    y,
    cv=StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    ),
    method="predict_proba",
    n_jobs=-1,
)[:, 1]

oof_probabilities = np.round(oof_probabilities, 4)

threshold = chosen_threshold["threshold"]

risk_bands = np.where(
    oof_probabilities >= threshold,
    "High",
    np.where(
        oof_probabilities >= threshold / 2,
        "Medium",
        "Low",
    ),
)

churn_scores = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "churn_probability": oof_probabilities,
    "risk_band": risk_bands,
})

churn_scores.to_csv(
    OUTPUT / "churn_scores.csv", index=False
)

oof_auc = roc_auc_score(y, oof_probabilities)

rows_per_band = {}
churn_rate_per_band = {}

for band in ["High", "Medium", "Low"]:
    mask = risk_bands == band
    rows_per_band[band] = int(mask.sum())
    churn_rate_per_band[band] = (
        float(y[mask].mean()) if mask.sum() else 0.0
    )

summary = {
    "oof_roc_auc": float(oof_auc),
    "threshold": float(threshold),
    "rows_per_band": rows_per_band,
    "churn_rate_per_band": churn_rate_per_band,
}

save_json("churn_scores_summary.json", summary)

print("\nChurn score summary:")
print(json.dumps(summary, indent=4))


# ------------------------------------------------------------
# D8: FINAL OUTPUT CHECK
# ------------------------------------------------------------

required_files = [
    "split_and_baseline.json",
    "leakage_scan.csv",
    "leakage_model_comparison.csv",
    "model_comparison.csv",
    "imbalance_comparison.csv",
    "threshold_table.csv",
    "chosen_threshold.json",
    "lr_coefficients.csv",
    "churn_scores.csv",
    "churn_scores_summary.json",
]

print("\nPART D OUTPUT CHECK")
print("=" * 65)

for filename in required_files:
    path = OUTPUT / filename
    print(
        f"{'OK' if path.exists() else 'MISSING'}  {filename}"
    )

print("\nPart D script finished.")
