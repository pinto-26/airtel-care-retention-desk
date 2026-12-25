import pandas as pd


def load_data():
    """Load the cleaned subscriber dataset."""

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    return subscribers
def create_tenure_group(subscribers):
    """Categorise subscribers based on their tenure."""

    subscribers = subscribers.copy()

    subscribers["tenure_group"] = pd.cut(
        subscribers["tenure_months"],
        bins=[0, 6, 12, 24, 48, float("inf")],
        labels=["0-6", "7-12", "13-24", "25-48", "Above 48"]
    )
    return subscribers

def create_charge_group(subscribers):
    """Categorise subscribers based on monthly charges."""

    subscribers = subscribers.copy()

    subscribers["charge_group"] = pd.qcut(
        subscribers["monthly_charges_inr"],
        q=4,
        labels=["Low", "Medium-Low", "Medium-High", "High"]
    )

    return subscribers
def create_support_call_group(subscribers):
    """Categorise subscribers based on support calls."""

    subscribers = subscribers.copy()

    subscribers["support_call_group"] = pd.cut(
        subscribers["support_calls_30d"],
        bins=[-1, 0, 2, float("inf")],
        labels=["No Calls", "1-2 Calls", "3+ Calls"]
    )

    return subscribers

def select_features(subscribers):
    """Select relevant features for churn prediction."""

    feature_columns = [
        "contract",
        "city",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tenure_group",
        "charge_group",
        "support_call_group"
    ]

    X = subscribers[feature_columns].copy()
    y = subscribers["churned"].copy()

    return X, y
if __name__ == "__main__":
    subscribers = load_data()
    subscribers = create_tenure_group(subscribers)
    subscribers = create_charge_group(subscribers)
    subscribers = create_support_call_group(subscribers)


    print(subscribers[[
         "tenure_group",
        "charge_group",
        "support_call_group"
    ]].head(10))