import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).parent / "edge_ai.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


if __name__ == "__main__":
    conn = get_connection()

    tables = [
        "weather_reference",
        "sensors",
        "sensor_readings",
        "anomaly_results",
        "fault_events",
        "reliability_scores",
        "aggregation_results",
        "evaluation_runs",
        "evaluation_metrics",
        "fault_condition_evaluations",
    ]

    print("Database:", DB_PATH)
    print("\nTable row counts:")

    for table in tables:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f" - {table}: {count:,}")

    conn.close()