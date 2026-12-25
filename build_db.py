
import sqlite3
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "care.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"


def connect_db():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection

def build_database():
    # Start with a fresh database
    if DB_PATH.exists():
        DB_PATH.unlink()

    connection = connect_db()

    try:
        # Create all five tables
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        connection.executescript(schema)

        # Define source files and columns to load
        tables = {
            "plans": (
                "data/plans.csv",
                ["plan_id", "plan_name", "line",
                 "monthly_price_inr", "data_cap_gb"]
            ),
            "agents": (
                "data/agents.csv",
                ["agent_id", "agent_name", "city",
                 "hours_before", "hours_after"]
            ),
            "subscribers": (
                "data/clean/subscribers.csv",
                ["subscriber_id", "name", "phone", "city",
                 "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d",
                 "autopay", "signup_date", "cancellation_reason",
                 "retention_offer_declined", "churned"]
            ),
            "tickets": (
                "data/clean/tickets.csv",
                ["ticket_id", "subscriber_id", "created_at",
                 "category", "channel", "priority", "city",
                 "agent_id", "resolution_hours", "text"]
            ),
            "monthly_usage": (
                "data/clean/monthly_usage.csv",
                ["subscriber_id", "month", "data_gb"]
            )
        }

        # Load each CSV into its corresponding table
        for table_name, (file_path, columns) in tables.items():
            dataframe = pd.read_csv(BASE_DIR / file_path)

            dataframe = dataframe[columns]

            dataframe.to_sql(
                table_name,
                connection,
                if_exists="append",
                index=False
            )

            print(f"Loaded {len(dataframe)} rows into {table_name}")

        connection.commit()
        print("\nDatabase created successfully.")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

def save_db_counts():
    connection = connect_db()

    try:
        table_names = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage"
        ]

        results = []

        for table in table_names:
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            results.append({
                "table": table,
                "rows": count
            })

        report = pd.DataFrame(results)

        output_path = BASE_DIR / "outputs" / "db_counts.csv"
        report.to_csv(output_path, index=False)

        print("\nDatabase row counts:")
        print(report.to_string(index=False))
        print(f"\nReport saved to {output_path}")

    finally:
        connection.close()

def test_constraints():
    connection = connect_db()
    results = []

    # Get existing values so we can deliberately create conflicts
    existing_phone = connection.execute(
        "SELECT phone FROM subscribers LIMIT 1"
    ).fetchone()[0]

    existing_agent = connection.execute(
        "SELECT agent_id FROM agents LIMIT 1"
    ).fetchone()[0]

    def attempt(test_name, sql, values):
        try:
            connection.execute(sql, values)
            results.append({
                "test": test_name,
                "raised": False,
                "message": "Insert unexpectedly succeeded"
            })
        except sqlite3.IntegrityError as error:
            results.append({
                "test": test_name,
                "raised": True,
                "message": str(error)
            })
        finally:
            connection.rollback()

    subscriber_insert = """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id,
            contract, tenure_months, monthly_charges_inr,
            autopay, retention_offer_declined, churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    # 1. Foreign key: unknown plan
    attempt(
        "fk_unknown_plan",
        subscriber_insert,
        ("TEST001", "Test User", "9990000001", "Delhi",
         "P99", "Monthly", 12, 500, 1, 0, 0)
    )

    # 2. Primary key: duplicate subscriber ID
    attempt(
        "pk_duplicate",
        subscriber_insert,
        ("S0001", "Duplicate User", "9990000002", "Delhi",
         "P01", "Monthly", 12, 500, 1, 0, 0)
    )

    # 3. Unique constraint: duplicate phone
    attempt(
        "unique_phone",
        subscriber_insert,
        ("TEST003", "Test User", existing_phone, "Delhi",
         "P01", "Monthly", 12, 500, 1, 0, 0)
    )

    # 4. NOT NULL: missing subscriber name
    attempt(
        "not_null_name",
        subscriber_insert,
        ("TEST004", None, "9990000004", "Delhi",
         "P01", "Monthly", 12, 500, 1, 0, 0)
    )

    # 5. Foreign key: unknown subscriber in ticket
    attempt(
        "fk_unknown_subscriber",
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at,
            category, channel, priority, city,
            agent_id, resolution_hours, text
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("TESTT001", "S9999", "2026-12-17",
         "Billing", "Phone", "High", "Delhi",
         existing_agent, 2.0, "Test ticket")
    )

    # 6. Check default values
    try:
        connection.execute(
            subscriber_insert,
            ("TEST006", "Default Test", "9990000006", "Delhi",
             "P01", "Monthly", 12, 500, 1, 0, 0)
        )

        defaults = connection.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            ("TEST006",)
        ).fetchone()

        results.append({
            "test": "default_values",
            "raised": False,
            "message": (
                f"country={defaults[0]};"
                f"support_calls_30d={defaults[1]}"
            )
        })

    except sqlite3.IntegrityError as error:
        results.append({
            "test": "default_values",
            "raised": True,
            "message": str(error)
        })

    finally:
        connection.rollback()
        connection.close()

    report = pd.DataFrame(results)
    output_path = BASE_DIR / "outputs" / "constraint_tests.csv"
    report.to_csv(output_path, index=False)

    print("\nConstraint test results:")
    print(report.to_string(index=False))
    print(f"\nReport saved to {output_path}")


if __name__ == "__main__":
    print("Building SQLite database...")
    build_database()

    print("\nTesting database constraints...")
    test_constraints()

    print("\nSaving database row counts...")
    save_db_counts()

    print("\nPart B database setup completed.")
