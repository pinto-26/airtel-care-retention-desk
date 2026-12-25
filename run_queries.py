
import sqlite3
import pandas as pd
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def run_queries():
    connection = sqlite3.connect(
        BASE_DIR / "data" / "care.db"
    )

    connection.execute("PRAGMA foreign_keys = ON")

    query_text = (BASE_DIR / "queries.sql").read_text(
        encoding="utf-8"
    )

    parts = re.split(
        r"^-- name: (\w+)\s*$",
        query_text,
        flags=re.M
    )

    for name, sql in zip(parts[1::2], parts[2::2]):
        dataframe = pd.read_sql_query(
            sql.strip().rstrip(";"),
            connection
        )

        if name == "q09_features":
            output_path = BASE_DIR / "outputs" / "subscriber_features.csv"
        else:
            output_path = BASE_DIR / "outputs" / f"sql_{name}.csv"
        dataframe.to_csv(output_path, index=False)

        print(f"{name}: {dataframe.shape}")
        print(f"Saved: {output_path}")

    connection.close()


if __name__ == "__main__":
    run_queries()
