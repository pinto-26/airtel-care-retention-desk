import pandas as pd
import matplotlib.pyplot as plt
def load_data():
    """Load the cleaned subscriber dataset."""

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    return subscribers
def check_dataset(subscribers):
    """Display basic information about the dataset."""

    print("\nDataset Shape:")
    print(subscribers.shape)

    print("\nColumn Names:")
    print(subscribers.columns.tolist())

    print("\nMissing Values:")
    print(subscribers.isnull().sum())

    print("\nData Types:")
    print(subscribers.dtypes)

def calculate_churn_summary(subscribers):
    """Calculate total churned subscribers and churn rate."""

    total_subscribers = len(subscribers)

    churned_subscribers = subscribers[
        subscribers["churned"] == 1
    ]

    churn_count = len(churned_subscribers)

    churn_rate = (
        churn_count / total_subscribers
    ) * 100

    print("\nChurn Summary:")
    print("Total subscribers:", total_subscribers)
    print("Churned subscribers:", churn_count)
    print("Churn rate:", round(churn_rate, 2), "%")

def analyse_churn_by_contract(subscribers):
    """Analyse churn rate for each contract type."""

    contract_churn = subscribers.groupby(
        "contract"
    )["churned"].mean() * 100

    print("\nChurn Rate by Contract:")
    print(contract_churn.round(2))

def analyse_churn_by_contract(subscribers):
    """Analyse churn rate for each contract type."""

    contract_churn = subscribers.groupby(
        "contract"
    )["churned"].mean() * 100

    print("\nChurn Rate by Contract:")
    print(contract_churn.round(2))

def analyse_churn_by_tenure(subscribers):
    """Analyse churn based on subscriber tenure."""

    subscribers = subscribers.copy()

    subscribers["tenure_group"] = pd.cut(
        subscribers["tenure_months"],
        bins=[0, 6, 12, 24, 48, float("inf")],
        labels=[
            "0-6 months",
            "7-12 months",
            "13-24 months",
            "25-48 months",
            "Above 48 months"
        ]
    )

    tenure_churn = subscribers.groupby(
        "tenure_group", observed=False
    )["churned"].mean() * 100

    print("\nChurn Rate by Tenure:")
    print(tenure_churn.round(2))

def analyse_churn_by_charges(subscribers):
    """Analyse churn based on monthly charges."""

    subscribers = subscribers.copy()

    subscribers["charge_group"] = pd.qcut(
        subscribers["monthly_charges_inr"],
        q=4,
        labels=[
            "Low",
            "Medium-Low",
            "Medium-High",
            "High"
        ]
    )

    charge_churn = subscribers.groupby(
        "charge_group", observed=False
    )["churned"].mean() * 100

    print("\nChurn Rate by Monthly Charges:")
    print(charge_churn.round(2))
def analyse_churn_by_city(subscribers):
    """Analyse churn rate across cities."""

    city_churn = subscribers.groupby(
        "city"
    )["churned"].mean() * 100

    print("\nChurn Rate by City:")
    print(city_churn.sort_values(ascending=False).round(2))


def analyse_churn_by_support_calls(subscribers):
    """Analyse churn based on support calls."""

    support_churn = subscribers.groupby(
        "support_calls_30d"
    )["churned"].mean() * 100

    print("\nChurn Rate by Support Calls:")
    print(support_churn.round(2))

def analyse_churn_by_autopay(subscribers):
    """Analyse churn based on autopay status."""

    autopay_churn = subscribers.groupby(
        "autopay"
    )["churned"].mean() * 100

    print("\nChurn Rate by Autopay:")
    print(autopay_churn.round(2))

def analyse_churn_by_payment_method(subscribers):
    """Analyse churn based on payment method."""

    payment_churn = subscribers.groupby(
        "payment_method"
    )["churned"].mean() * 100

    print("\nChurn Rate by Payment Method:")
    print(payment_churn.round(2))

def plot_churn_by_contract(subscribers):
    """Create a bar chart showing churn rate by contract."""

    churn_rates = (
        subscribers.groupby("contract")["churned"].mean() * 100
    )

    plt.figure(figsize=(8, 5))
    churn_rates.plot(kind="bar")

    plt.title("Churn Rate by Contract")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=0)

    plt.tight_layout()
    plt.savefig("outputs/churn_by_contract.png")
    plt.show()
def plot_churn_by_tenure(subscribers):
    """Create a bar chart showing churn rate by tenure group."""

    data = subscribers.copy()

    data["tenure_group"] = pd.cut(
        data["tenure_months"],
        bins=[0, 6, 12, 24, 48, float("inf")],
        labels=["0-6", "7-12", "13-24", "25-48", "Above 48"]
    )

    churn_rates = (
        data.groupby("tenure_group", observed=False)["churned"].mean() * 100
    )

    plt.figure(figsize=(8, 5))
    churn_rates.plot(kind="bar")

    plt.title("Churn Rate by Customer Tenure")
    plt.xlabel("Tenure (Months)")
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=0)

    plt.tight_layout()
    plt.savefig("outputs/churn_by_tenure.png")
    plt.show()

def plot_churn_by_charges(subscribers):
    """Create a bar chart showing churn rate by monthly charges."""

    data = subscribers.copy()

    data["charge_group"] = pd.qcut(
        data["monthly_charges_inr"],
        q=4,
        labels=["Low", "Medium-Low", "Medium-High", "High"]
    )

    churn_rates = (
        data.groupby("charge_group", observed=False)["churned"].mean() * 100
    )

    plt.figure(figsize=(8, 5))
    churn_rates.plot(kind="bar")

    plt.title("Churn Rate by Monthly Charges")
    plt.xlabel("Monthly Charge Group")
    plt.ylabel("Churn Rate (%)")
    plt.xticks(rotation=0)

    plt.tight_layout()
    plt.savefig("outputs/churn_by_charges.png")
    plt.show()


def run_eda():
    """Run the complete exploratory data analysis."""

    subscribers = load_data()

    check_dataset(subscribers)

    calculate_churn_summary(subscribers)

    analyse_churn_by_contract(subscribers)

    analyse_churn_by_city(subscribers)

    analyse_churn_by_tenure(subscribers)

    analyse_churn_by_charges(subscribers)

    analyse_churn_by_support_calls(subscribers)
    analyse_churn_by_autopay(subscribers)
    plot_churn_by_contract(subscribers)
    plot_churn_by_tenure(subscribers)
    plot_churn_by_charges(subscribers)





if __name__ == "__main__":
    run_eda()
