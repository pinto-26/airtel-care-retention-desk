import random
import pandas as pd
def load_data():
    """Load cleaned subscribers and return the dataset."""

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv"
    )

    return subscribers

def select_experiment_sample(subscribers):
    """Select 200 subscribers with valid monthly charges."""

    eligible = subscribers[
        subscribers["monthly_charges_inr"].notna()
    ].copy()

    eligible = eligible.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)

    rng = random.Random(7)

    selected_indices = rng.sample(
        range(len(eligible)), 200
    )

    sample = eligible.iloc[selected_indices].copy()

    return sample

def hide_charges(sample):
    """Hide the original monthly charges for the experiment."""

    experiment = sample[
        ["subscriber_id", "plan_id", "monthly_charges_inr"]
    ].copy()

    experiment = experiment.rename(
        columns={
            "monthly_charges_inr": "actual_charges"
        }
    )

    experiment["monthly_charges_inr"] = None

    return experiment

def impute_global_mean(experiment, subscribers):
    """Fill missing charges using the overall mean."""

    mean_charge = subscribers[
        "monthly_charges_inr"
    ].mean()

    experiment = experiment.copy()

    experiment["global_mean"] = mean_charge

    return experiment

def impute_global_median(experiment, subscribers):
    """Fill missing charges using the overall median."""

    median_charge = subscribers[
        "monthly_charges_inr"
    ].median()

    experiment = experiment.copy()

    experiment["global_median"] = median_charge

    return experiment

def impute_plan_median(experiment, subscribers):
    """Fill missing charges using each plan's median."""

    plan_medians = subscribers.groupby(
        "plan_id"
    )["monthly_charges_inr"].median()

    experiment = experiment.copy()

    experiment["plan_median"] = experiment[
        "plan_id"
    ].map(plan_medians)

    return experiment




def calculate_mae(actual, predicted):
    """Calculate Mean Absolute Error."""

    mae = (actual - predicted).abs().mean()

    return round(mae, 2)

def build_experiment_results(experiment):
    """Compare the MAE of all three imputation strategies."""

    actual = experiment["actual_charges"]

    results = [
        {
            "strategy": "global_mean",
            "mae_inr": calculate_mae(
                actual, experiment["global_mean"]
            )
        },
        {
            "strategy": "global_median",
            "mae_inr": calculate_mae(
                actual, experiment["global_median"]
            )
        },
        {
            "strategy": "plan_median",
            "mae_inr": calculate_mae(
                actual, experiment["plan_median"]
            )
        }
    ]

    return pd.DataFrame(results)



def save_results(results):
        """Save imputation experiment results."""

        results.to_csv(
            "outputs/imputation_experiment.csv",
            index=False
        )

        print("Imputation experiment completed.")
        print(results)
        print("Results saved to outputs/imputation_experiment.csv")


def run_imputation_experiment():
    """Run the complete imputation experiment."""

    subscribers = load_data()

    sample = select_experiment_sample(subscribers)

    experiment = hide_charges(sample)

    experiment = impute_global_mean(
        experiment, subscribers
    )

    experiment = impute_global_median(
        experiment, subscribers
    )

    experiment = impute_plan_median(
        experiment, subscribers
    )

    results = build_experiment_results(experiment)

    save_results(results)


if __name__ == "__main__":
    run_imputation_experiment()