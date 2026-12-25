
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets.dropna(subset=["resolution_hours"])

    city_means = (
        closed[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots()

    city_means.plot(kind="bar", ax=ax)

    highest_city = city_means.idxmax()
    highest_mean = city_means.max()

    ax.set_title(
        f"{highest_city} has highest mean: {highest_mean:.1f} hours"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_ylim(bottom=0)

    return fig


def chart_resolution_hist(tickets):
    closed = tickets.dropna(subset=["resolution_hours"])

    fig, ax = plt.subplots()

    ax.hist(closed["resolution_hours"], bins=20)

    ax.set_title(
        f"Resolution time distribution: {len(closed)} closed tickets"
    )
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")

    return fig


def chart_corr_heatmap(features):
    numeric_features = features.select_dtypes(include="number")
    correlation = numeric_features.corr()

    fig, ax = plt.subplots()

    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(correlation.columns, rotation=90)
    ax.set_yticklabels(correlation.columns)

    ax.set_title(
        f"Feature correlation heatmap: {len(correlation.columns)} numeric features"
    )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    return fig
