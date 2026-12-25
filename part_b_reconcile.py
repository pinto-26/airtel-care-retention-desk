
import sqlite3
import pandas as pd
import numpy as np
import duckdb
import time
import re
from pathlib import Path

# SQL rounds exact halves differently from pandas.
# The extra 1e-9 handles floating-point representation at the 0.01 boundary.

BASE_DIR = Path(__file__).resolve().parent



def load_inputs():
    connection = sqlite3.connect(BASE_DIR / "data" / "care.db")

    tables = {
        "plans": pd.read_sql_query("SELECT * FROM plans", connection),
        "subscribers": pd.read_sql_query("SELECT * FROM subscribers", connection),
        "tickets": pd.read_sql_query("SELECT * FROM tickets", connection),
        "monthly_usage": pd.read_sql_query(
            "SELECT * FROM monthly_usage", connection
        ),
    }

    query_text = (BASE_DIR / "queries.sql").read_text(encoding="utf-8")

    parts = re.split(
        r"^-- name: (\w+)\s*$",
        query_text,
        flags=re.M
    )

    sql_queries = {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }

    sql_results = {
        "q02": pd.read_csv(BASE_DIR / "outputs" / "sql_q02_plan_summary.csv"),
        "q03": pd.read_csv(BASE_DIR / "outputs" / "sql_q03_plan_leftjoin.csv"),
        "q05": pd.read_csv(BASE_DIR / "outputs" / "sql_q05_set_operations.csv"),
        "q07": pd.read_csv(BASE_DIR / "outputs" / "sql_q07_top_per_city.csv"),
        "q08": pd.read_csv(BASE_DIR / "outputs" / "sql_q08_usage_trend.csv"),
    }

    return connection, tables, sql_queries, sql_results


# --------------------------------------------------
# 2. PANDAS: Q02 PLAN SUMMARY
# --------------------------------------------------

def reconcile_q02(tables):
    plans = tables["plans"]
    subscribers = tables["subscribers"]

    summary = (
        subscribers.groupby("plan_id")
        .agg(
            subscriber_count=("subscriber_id", "count"),
            avg_monthly_charges=("monthly_charges_inr", "mean"),
            churned_count=("churned", "sum")
        )
        .reset_index()
    )

    result = plans.merge(
        summary,
        on="plan_id",
        how="inner"
    )

    result["avg_monthly_charges"] = (
        result["avg_monthly_charges"].round(2)
    )

    result["churn_rate_pct"] = (
        100 * result["churned_count"] / result["subscriber_count"]
    ).round(2)

    result = result[
        [
            "plan_id",
            "plan_name",
            "subscriber_count",
            "avg_monthly_charges",
            "churn_rate_pct"
        ]
    ]

    return result.sort_values("plan_id").reset_index(drop=True)


# --------------------------------------------------
# 3. PANDAS: Q03 LEFT JOIN
# --------------------------------------------------

def reconcile_q03(tables):
    plans = tables["plans"]
    subscribers = tables["subscribers"]

    summary = (
        subscribers.groupby("plan_id")
        .agg(
            subscriber_count=("subscriber_id", "count")
        )
        .reset_index()
    )

    result = plans.merge(
        summary,
        on="plan_id",
        how="left"
    )

    result["subscriber_count"] = (
        result["subscriber_count"].fillna(0).astype(int)
    )

    result = result[
        ["plan_id", "plan_name", "subscriber_count"]
    ]

    return result.sort_values("plan_id").reset_index(drop=True)


# --------------------------------------------------
# 4. PANDAS: Q05 SET OPERATIONS
# --------------------------------------------------

def reconcile_q05(tables):
    tickets = tables["tickets"]

    billing = set(
        tickets.loc[
            tickets["category"] == "Billing",
            "subscriber_id"
        ]
    )

    router = set(
        tickets.loc[
            tickets["category"] == "Router",
            "subscriber_id"
        ]
    )

    result = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])

    return result


# --------------------------------------------------
# 5. PANDAS: Q07 TOP THREE PER CITY
# --------------------------------------------------

def reconcile_q07_pandas(tables):
    subscribers = tables["subscribers"].copy()

    subscribers = subscribers.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    grouped = subscribers.groupby("city", sort=False)

    subscribers["row_num"] = grouped.cumcount() + 1

    subscribers["rnk"] = (
        subscribers.groupby(
            ["city", "monthly_charges_inr"]
        )["monthly_charges_inr"]
        .transform("size")
    )

    subscribers["rnk"] = (
        subscribers.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    subscribers["dense_rnk"] = (
        subscribers.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    subscribers["city_avg_charges_inr"] = (
        subscribers.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    result = subscribers.loc[
        subscribers["row_num"] <= 3,
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr"
        ]
    ]

    return result.reset_index(drop=True)


# --------------------------------------------------
# 6. PANDAS: Q08 USAGE TREND
# --------------------------------------------------

def reconcile_q08(tables):
    usage = tables["monthly_usage"].copy()

    usage = usage.sort_values(
        ["subscriber_id", "month"]
    )

    grouped = usage.groupby("subscriber_id")

    usage["previous_month_usage"] = (
        grouped["data_gb"].shift(1)
    )

    usage["usage_3m_avg_gb"] = (
        grouped["data_gb"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    october = usage.loc[
        usage["month"] == "2026-10"
    ].copy()

    october["usage_change_pct"] = (
        100
        * (
            october["data_gb"] - october["previous_month_usage"]
        )
        / october["previous_month_usage"].replace(0, np.nan)
    ).round(2)

    october["usage_3m_avg_gb"] = (
        october["usage_3m_avg_gb"].round(2)
    )

    result = october[
        [
            "subscriber_id",
            "data_gb",
            "previous_month_usage",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    ].rename(
        columns={
            "data_gb": "usage_oct_gb",
            "previous_month_usage": "usage_sep_gb"
        }
    )

    return result.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)


# --------------------------------------------------
# 7. DUCKDB: Q07 TOP THREE PER CITY
# --------------------------------------------------

def reconcile_q07_duckdb(tables):
    subscribers = tables["subscribers"]

    duckdb.register("subscribers_df", subscribers)

    result = duckdb.sql("""
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,

                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC, subscriber_id
                ) AS row_num,

                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,

                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,

                ROUND(
                    AVG(monthly_charges_inr) OVER (
                        PARTITION BY city
                    ),
                    2
                ) AS city_avg_charges_inr

            FROM subscribers_df
        )

        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr

        FROM ranked
        WHERE row_num <= 3
        ORDER BY city, row_num
    """).df()

    return result


# --------------------------------------------------
# 8. COMPARE TWO DATAFRAMES
# --------------------------------------------------

def compare_dataframes(sql_df, other_df, numeric_columns):
    if sql_df.shape != other_df.shape:
        return False

    if list(sql_df.columns) != list(other_df.columns):
        return False

    for column in sql_df.columns:
        if column in numeric_columns:
            sql_values = sql_df[column].to_numpy(dtype=float)
            other_values = other_df[column].to_numpy(dtype=float)

            if not np.all(
                np.isclose(
                    sql_values,
                    other_values,
                    atol=0.01 + 1e-9,
                    rtol=0,
                    equal_nan=True
                )
            ):
                return False

        else:
            if not sql_df[column].equals(other_df[column]):
                return False

    return True


# --------------------------------------------------
# 9. Q01 UNPAGED ROW COUNT
# --------------------------------------------------

def save_q01_unpaged_count(connection, sql_queries):
    q01 = sql_queries["q01_filter"]

    unpaged_query = re.sub(
        r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$",
        "",
        q01,
        flags=re.I
    )

    count = pd.read_sql_query(
        f"SELECT COUNT(*) AS total_rows FROM ({unpaged_query})",
        connection
    ).iloc[0, 0]

    output_path = BASE_DIR / "outputs" / "q01_unpaged_rows.txt"
    output_path.write_text(str(count), encoding="utf-8")

    print(f"Q01 unpaged rows: {count}")


# --------------------------------------------------
# 10. MEASURE EXECUTION TIMES
# --------------------------------------------------

def measure_time(function):
    start = time.perf_counter()
    function()
    return round(time.perf_counter() - start, 6)


def save_engine_comparison(connection, tables, sql_queries):
    results = []

    pandas_functions = {
        "q07": lambda: reconcile_q07_pandas(tables),
        "q08": lambda: reconcile_q08(tables)
    }

    duckdb_functions = {
        "q07": lambda: reconcile_q07_duckdb(tables),
        "q08": lambda: reconcile_q08_duckdb(tables)
    }

    for query in ["q07", "q08"]:

        sqlite_seconds = measure_time(
            lambda: pd.read_sql_query(
                sql_queries["q07_top_per_city" if query == "q07" else "q08_usage_trend"],
                connection
            )
        )

        pandas_seconds = measure_time(
            pandas_functions[query]
        )

        duckdb_seconds = measure_time(
            duckdb_functions[query]
        )

        results.extend([
            {
                "engine": "SQLite",
                "query": query,
                "seconds": sqlite_seconds
            },
            {
                "engine": "pandas",
                "query": query,
                "seconds": pandas_seconds
            },
            {
                "engine": "DuckDB",
                "query": query,
                "seconds": duckdb_seconds
            }
        ])

    report = pd.DataFrame(results)

    output_path = BASE_DIR / "outputs" / "engine_comparison.csv"
    report.to_csv(output_path, index=False)

    print("\nEngine execution-time comparison:")
    print(report.to_string(index=False))


# --------------------------------------------------
# 11. DUCKDB: Q08 USAGE TREND
# --------------------------------------------------

def reconcile_q08_duckdb(tables):
    usage = tables["monthly_usage"]

    duckdb.register("usage_df", usage)

    result = duckdb.sql("""
        WITH monthly AS (
            SELECT
                subscriber_id,
                month,
                data_gb,

                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS previous_month_usage,

                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_gb

            FROM usage_df
        )

        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            previous_month_usage AS usage_sep_gb,

            ROUND(
                100.0 * (data_gb - previous_month_usage)
                / NULLIF(previous_month_usage, 0),
                2
            ) AS usage_change_pct,

            ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb

        FROM monthly
        WHERE month = '2026-10'
        ORDER BY subscriber_id
    """).df()

    return result


# --------------------------------------------------
# 12. RUN ALL RECONCILIATION CHECKS
# --------------------------------------------------

def run_reconciliation():
    connection, tables, sql_queries, sql_results = load_inputs()

    pandas_results = {
        "q02": reconcile_q02(tables),
        "q03": reconcile_q03(tables),
        "q05": reconcile_q05(tables),
        "q07": reconcile_q07_pandas(tables),
        "q08": reconcile_q08(tables)
    }

    duckdb_q07 = reconcile_q07_duckdb(tables)

    numeric_columns = {
        "q02": [
            "subscriber_count",
            "avg_monthly_charges",
            "churn_rate_pct"
        ],
        "q03": ["subscriber_count"],
        "q05": [
            "n_union_all",
            "n_union",
            "n_intersect",
            "n_billing_only"
        ],
        "q07": [
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr"
        ],
        "q08": [
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    }

    reconciliation_rows = []

    for query, other_df in pandas_results.items():
        sql_df = sql_results[query]

        match = compare_dataframes(
            sql_df,
            other_df,
            numeric_columns[query]
        )

        reconciliation_rows.append({
            "query": query,
            "engine": "pandas",
            "rows_sql": len(sql_df),
            "rows_other": len(other_df),
            "match": match
        })

    duckdb_match = compare_dataframes(
        sql_results["q07"],
        duckdb_q07,
        numeric_columns["q07"]
    )

    reconciliation_rows.append({
        "query": "q07",
        "engine": "duckdb",
        "rows_sql": len(sql_results["q07"]),
        "rows_other": len(duckdb_q07),
        "match": duckdb_match
    })

    report = pd.DataFrame(reconciliation_rows)

    output_path = (
        BASE_DIR / "outputs" / "sql_pandas_reconciliation.csv"
    )

    report.to_csv(output_path, index=False)

    print("\nReconciliation results:")
    print(report.to_string(index=False))

    save_q01_unpaged_count(connection, sql_queries)

    save_engine_comparison(
        connection,
        tables,
        sql_queries
    )

    connection.close()

    if report["match"].all():
        print("\nAll six reconciliation checks passed.")
    else:
        print("\nWARNING: One or more reconciliation checks failed.")
        raise AssertionError(
            "Reconciliation failed. Inspect the report above."
        )


if __name__ == "__main__":
    run_reconciliation()
