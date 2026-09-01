import csv
import sqlite3
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DB_PATH = PROJECT_ROOT / "database" / "edge_ai.db"

WEATHER_CLEANED = PROJECT_ROOT / "data" / "processed" / "weather_cleaned.csv"
SIMULATED_SENSOR_DATA = (
    PROJECT_ROOT / "data" / "simulated" / "simulated_sensor_data.csv"
)
WEATHER_WITH_ANOMALIES = (
    PROJECT_ROOT / "data" / "processed" / "weather_with_anomalies.csv"
)
RESILIENT_AGGREGATION = (
    PROJECT_ROOT / "data" / "processed" / "resilient_aggregation.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results"


# ============================================================
# DATABASE CONNECTION
# ============================================================

def connect_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    # Foreign-key enforcement
    conn.execute("PRAGMA foreign_keys = ON")

    # Better concurrent read/write behavior for future live IoT use
    conn.execute("PRAGMA journal_mode = WAL")

    # Reasonable durability
    conn.execute("PRAGMA synchronous = NORMAL")

    return conn


# ============================================================
# SCHEMA
# ============================================================

def create_schema(conn):
    cursor = conn.cursor()

    cursor.executescript(
        """
        DROP TABLE IF EXISTS fault_condition_evaluations;
        DROP TABLE IF EXISTS evaluation_metrics;
        DROP TABLE IF EXISTS evaluation_runs;

        DROP TABLE IF EXISTS aggregation_results;
        DROP TABLE IF EXISTS reliability_scores;
        DROP TABLE IF EXISTS fault_events;
        DROP TABLE IF EXISTS anomaly_results;

        DROP TABLE IF EXISTS sensor_readings;
        DROP TABLE IF EXISTS sensors;
        DROP TABLE IF EXISTS weather_reference;


        --------------------------------------------------------
        -- Historical cleaned weather data
        --------------------------------------------------------

        CREATE TABLE weather_reference (
            weather_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,

            temperature_c REAL,
            dew_point_c REAL,
            relative_humidity REAL,
            precipitation_mm REAL,
            wind_direction_deg REAL,
            wind_speed_kmh REAL,
            sea_level_pressure_hpa REAL,
            weather_condition TEXT,

            wind_speed_change REAL,
            wind_anomaly INTEGER
        );


        --------------------------------------------------------
        -- Sensor/device registry
        --------------------------------------------------------

        CREATE TABLE sensors (
            sensor_id TEXT PRIMARY KEY,
            sensor_name TEXT,
            source_type TEXT NOT NULL,
            status TEXT DEFAULT 'unknown',
            created_at TEXT,
            last_seen_at TEXT
        );


        --------------------------------------------------------
        -- Sensor readings
        --
        -- Designed for both:
        --   simulated data
        --   future live IoT data
        --------------------------------------------------------

        CREATE TABLE sensor_readings (
            reading_id INTEGER PRIMARY KEY AUTOINCREMENT,

            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,

            temperature_c REAL,
            dew_point_c REAL,
            relative_humidity REAL,
            wind_speed_kmh REAL,
            sea_level_pressure_hpa REAL,

            source_type TEXT NOT NULL,

            created_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (sensor_id)
                REFERENCES sensors(sensor_id),

            UNIQUE(sensor_id, timestamp)
        );


        --------------------------------------------------------
        -- Anomaly detection results
        --------------------------------------------------------

        CREATE TABLE anomaly_results (
            anomaly_id INTEGER PRIMARY KEY AUTOINCREMENT,

            reading_id INTEGER,
            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,

            anomaly_detected INTEGER DEFAULT 0,
            anomaly_type TEXT,

            fault_injected INTEGER DEFAULT 0,
            faulty_features TEXT,

            isolated_missing INTEGER DEFAULT 0,
            communication_gap INTEGER DEFAULT 0,
            missing_reading INTEGER DEFAULT 0,

            availability_status TEXT,

            cross_sensor_anomaly INTEGER DEFAULT 0,
            gradual_drift INTEGER DEFAULT 0,

            temperature_c_consensus REAL,
            dew_point_c_consensus REAL,
            relative_humidity_consensus REAL,
            wind_speed_kmh_consensus REAL,
            sea_level_pressure_hpa_consensus REAL,

            temperature_c_robust_score REAL,
            dew_point_c_robust_score REAL,
            relative_humidity_robust_score REAL,
            wind_speed_kmh_robust_score REAL,
            sea_level_pressure_hpa_robust_score REAL,

            FOREIGN KEY (reading_id)
                REFERENCES sensor_readings(reading_id)
        );


        --------------------------------------------------------
        -- Fault events / ground truth
        --------------------------------------------------------

        CREATE TABLE fault_events (
            fault_event_id INTEGER PRIMARY KEY AUTOINCREMENT,

            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,

            fault_type TEXT,
            faulty_features TEXT,
            is_injected INTEGER DEFAULT 0,

            FOREIGN KEY (sensor_id)
                REFERENCES sensors(sensor_id)
        );


        --------------------------------------------------------
        -- Reliability scores
        --
        -- Created now because reliability is part of the
        -- Edge-AI architecture. It will be populated only
        -- from an actual reliability output.
        --------------------------------------------------------

        CREATE TABLE reliability_scores (
            reliability_id INTEGER PRIMARY KEY AUTOINCREMENT,

            sensor_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,

            reliability_score REAL,

            calculation_method TEXT,

            FOREIGN KEY (sensor_id)
                REFERENCES sensors(sensor_id),

            UNIQUE(sensor_id, timestamp)
        );


        --------------------------------------------------------
        -- Resilient aggregation results
        --------------------------------------------------------

        CREATE TABLE aggregation_results (
            aggregation_id INTEGER PRIMARY KEY AUTOINCREMENT,

            timestamp TEXT NOT NULL,
            method TEXT NOT NULL,

            temperature_c REAL,
            dew_point_c REAL,
            relative_humidity REAL,
            wind_speed_kmh REAL,
            sea_level_pressure_hpa REAL,

            created_at TEXT DEFAULT CURRENT_TIMESTAMP,

            UNIQUE(timestamp, method)
        );


        --------------------------------------------------------
        -- Evaluation runs
        --------------------------------------------------------

        CREATE TABLE evaluation_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,

            run_name TEXT NOT NULL,
            algorithm TEXT,
            dataset TEXT,
            description TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );


        --------------------------------------------------------
        -- General evaluation metrics
        --------------------------------------------------------

        CREATE TABLE evaluation_metrics (
            metric_id INTEGER PRIMARY KEY AUTOINCREMENT,

            run_id INTEGER,

            feature TEXT,
            method TEXT,

            mae REAL,
            rmse REAL,
            r_squared REAL,
            valid_records INTEGER,

            FOREIGN KEY (run_id)
                REFERENCES evaluation_runs(run_id)
        );


        --------------------------------------------------------
        -- Fault-condition evaluation
        --------------------------------------------------------

        CREATE TABLE fault_condition_evaluations (
            evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,

            condition TEXT,
            feature TEXT,
            method TEXT,

            mae REAL,
            rmse REAL,
            r_squared REAL,

            valid_records INTEGER,
            condition_records INTEGER
        );


        --------------------------------------------------------
        -- INDEXES
        --------------------------------------------------------

        CREATE INDEX idx_weather_timestamp
            ON weather_reference(timestamp);

        CREATE INDEX idx_sensor_readings_sensor_timestamp
            ON sensor_readings(sensor_id, timestamp);

        CREATE INDEX idx_sensor_readings_timestamp
            ON sensor_readings(timestamp);

        CREATE INDEX idx_anomaly_sensor_timestamp
            ON anomaly_results(sensor_id, timestamp);

        CREATE INDEX idx_anomaly_detected
            ON anomaly_results(anomaly_detected);

        CREATE INDEX idx_fault_sensor_timestamp
            ON fault_events(sensor_id, timestamp);

        CREATE INDEX idx_aggregation_timestamp
            ON aggregation_results(timestamp);

        CREATE INDEX idx_evaluation_feature_method
            ON evaluation_metrics(feature, method);

        CREATE INDEX idx_fault_condition
            ON fault_condition_evaluations(condition, feature, method);
        """
    )

    conn.commit()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_bool(value):
    if value is None:
        return 0

    value = str(value).strip().lower()

    if value in {"true", "1", "yes"}:
        return 1

    return 0


def normalize_number(value):
    if value is None:
        return None

    value = str(value).strip()

    if value == "" or value.lower() == "nan":
        return None

    try:
        return float(value)
    except ValueError:
        return None


def normalize_text(value):
    if value is None:
        return None

    value = str(value).strip()

    if value == "" or value.lower() == "nan":
        return None

    return value


# ============================================================
# IMPORT CLEANED WEATHER
# ============================================================

def import_weather_reference(conn):
    print("\nImporting weather_cleaned.csv...")

    sql = """
        INSERT INTO weather_reference (
            timestamp,
            temperature_c,
            dew_point_c,
            relative_humidity,
            precipitation_mm,
            wind_direction_deg,
            wind_speed_kmh,
            sea_level_pressure_hpa,
            weather_condition,
            wind_speed_change,
            wind_anomaly
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    with open(WEATHER_CLEANED, "r", encoding="latin1", newline="") as file:
        reader = csv.DictReader(file)

        rows = []

        for row in reader:
            rows.append(
                (
                    normalize_text(row["timestamp"]),
                    normalize_number(row["temperature_c"]),
                    normalize_number(row["dew_point_c"]),
                    normalize_number(row["relative_humidity"]),
                    normalize_number(row["precipitation_mm"]),
                    normalize_number(row["wind_direction_deg"]),
                    normalize_number(row["wind_speed_kmh"]),
                    normalize_number(row["sea_level_pressure_hpa"]),
                    normalize_text(row["weather_condition"]),
                    normalize_number(row["wind_speed_change"]),
                    normalize_bool(row["wind_anomaly"]),
                )
            )

            if len(rows) >= 5000:
                conn.executemany(sql, rows)
                rows.clear()

        if rows:
            conn.executemany(sql, rows)

    conn.commit()

    count = conn.execute(
        "SELECT COUNT(*) FROM weather_reference"
    ).fetchone()[0]

    print(f"weather_reference rows: {count:,}")


# ============================================================
# IMPORT SIMULATED SENSOR DATA
# ============================================================

def import_simulated_sensor_data(conn):
    print("\nImporting simulated_sensor_data.csv...")

    insert_sensor = """
        INSERT OR IGNORE INTO sensors (
            sensor_id,
            sensor_name,
            source_type,
            status
        )
        VALUES (?, ?, ?, ?)
    """

    insert_reading = """
        INSERT OR IGNORE INTO sensor_readings (
            sensor_id,
            timestamp,
            temperature_c,
            dew_point_c,
            relative_humidity,
            wind_speed_kmh,
            sea_level_pressure_hpa,
            source_type
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """

    insert_fault = """
        INSERT INTO fault_events (
            sensor_id,
            timestamp,
            fault_type,
            faulty_features,
            is_injected
        )
        VALUES (?, ?, ?, ?, ?)
    """

    sensor_rows = []
    reading_rows = []
    fault_rows = []

    with open(
        SIMULATED_SENSOR_DATA,
        "r",
        encoding="latin1",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            sensor_id = normalize_text(row["sensor_id"])
            timestamp = normalize_text(row["timestamp"])

            if not sensor_id or not timestamp:
                continue

            sensor_rows.append(
                (
                    sensor_id,
                    f"Sensor {sensor_id.replace('sensor_', '')}",
                    "simulated",
                    "available",
                )
            )

            reading_rows.append(
                (
                    sensor_id,
                    timestamp,
                    normalize_number(row["temperature_c"]),
                    normalize_number(row["dew_point_c"]),
                    normalize_number(row["relative_humidity"]),
                    normalize_number(row["wind_speed_kmh"]),
                    normalize_number(row["sea_level_pressure_hpa"]),
                    "simulated",
                )
            )

            fault_injected = normalize_bool(row["fault_injected"])

            if fault_injected:
                fault_rows.append(
                    (
                        sensor_id,
                        timestamp,
                        "injected_fault",
                        normalize_text(row["faulty_features"]),
                        1,
                    )
                )

            if len(reading_rows) >= 5000:

                conn.executemany(insert_sensor, sensor_rows)
                conn.executemany(insert_reading, reading_rows)

                if fault_rows:
                    conn.executemany(insert_fault, fault_rows)

                sensor_rows.clear()
                reading_rows.clear()
                fault_rows.clear()

        if reading_rows:
            conn.executemany(insert_sensor, sensor_rows)
            conn.executemany(insert_reading, reading_rows)

        if fault_rows:
            conn.executemany(insert_fault, fault_rows)

    conn.commit()

    sensor_count = conn.execute(
        "SELECT COUNT(*) FROM sensors"
    ).fetchone()[0]

    reading_count = conn.execute(
        "SELECT COUNT(*) FROM sensor_readings"
    ).fetchone()[0]

    fault_count = conn.execute(
        "SELECT COUNT(*) FROM fault_events"
    ).fetchone()[0]

    print(f"sensors: {sensor_count:,}")
    print(f"sensor_readings rows: {reading_count:,}")
    print(f"fault_events rows: {fault_count:,}")


# ============================================================
# IMPORT ANOMALY INFORMATION
# ============================================================

def import_anomaly_results(conn):
    print("\nImporting anomaly information...")
    print("This may take a few minutes because the source is ~423 MB.")

    # Build lookup from (sensor_id, timestamp) -> reading_id
    print("Building sensor reading lookup...")

    lookup = {}

    cursor = conn.execute(
        """
        SELECT reading_id, sensor_id, timestamp
        FROM sensor_readings
        """
    )

    for reading_id, sensor_id, timestamp in cursor:
        lookup[(sensor_id, timestamp)] = reading_id

    print(f"Lookup entries: {len(lookup):,}")

    sql = """
        INSERT INTO anomaly_results (
            reading_id,
            sensor_id,
            timestamp,

            anomaly_detected,
            anomaly_type,

            fault_injected,
            faulty_features,

            isolated_missing,
            communication_gap,
            missing_reading,

            availability_status,

            cross_sensor_anomaly,
            gradual_drift,

            temperature_c_consensus,
            dew_point_c_consensus,
            relative_humidity_consensus,
            wind_speed_kmh_consensus,
            sea_level_pressure_hpa_consensus,

            temperature_c_robust_score,
            dew_point_c_robust_score,
            relative_humidity_robust_score,
            wind_speed_kmh_robust_score,
            sea_level_pressure_hpa_robust_score
        )
        VALUES (
            ?, ?, ?,
            ?, ?,
            ?, ?,
            ?, ?, ?,
            ?,
            ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?
        )
    """

    rows = []

    with open(
        WEATHER_WITH_ANOMALIES,
        "r",
        encoding="latin1",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            sensor_id = normalize_text(row["sensor_id"])
            timestamp = normalize_text(row["timestamp"])

            if not sensor_id or not timestamp:
                continue

            reading_id = lookup.get((sensor_id, timestamp))

            rows.append(
                (
                    reading_id,
                    sensor_id,
                    timestamp,

                    normalize_bool(row["anomaly_detected"]),
                    normalize_text(row["anomaly_type"]),

                    normalize_bool(row["fault_injected"]),
                    normalize_text(row["faulty_features"]),

                    normalize_bool(row["isolated_missing"]),
                    normalize_bool(row["communication_gap"]),
                    normalize_bool(row["missing_reading"]),

                    normalize_text(row["availability_status"]),

                    normalize_bool(row["cross_sensor_anomaly"]),
                    normalize_bool(row["gradual_drift"]),

                    normalize_number(row["temperature_c_consensus"]),
                    normalize_number(row["dew_point_c_consensus"]),
                    normalize_number(row["relative_humidity_consensus"]),
                    normalize_number(row["wind_speed_kmh_consensus"]),
                    normalize_number(row["sea_level_pressure_hpa_consensus"]),

                    normalize_number(row["temperature_c_robust_score"]),
                    normalize_number(row["dew_point_c_robust_score"]),
                    normalize_number(row["relative_humidity_robust_score"]),
                    normalize_number(row["wind_speed_kmh_robust_score"]),
                    normalize_number(row["sea_level_pressure_hpa_robust_score"]),
                )
            )

            if len(rows) >= 5000:
                conn.executemany(sql, rows)
                rows.clear()

        if rows:
            conn.executemany(sql, rows)

    conn.commit()

    count = conn.execute(
        "SELECT COUNT(*) FROM anomaly_results"
    ).fetchone()[0]

    print(f"anomaly_results rows: {count:,}")


# ============================================================
# IMPORT HYBRID V2 AGGREGATION
# ============================================================

def import_aggregation_results(conn):
    print("\nImporting resilient aggregation results...")

    sql = """
        INSERT OR IGNORE INTO aggregation_results (
            timestamp,
            method,
            temperature_c,
            dew_point_c,
            relative_humidity,
            wind_speed_kmh,
            sea_level_pressure_hpa
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """

    with open(
        RESILIENT_AGGREGATION,
        "r",
        encoding="latin1",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        rows = []

        for row in reader:

            rows.append(
                (
                    normalize_text(row["timestamp"]),
                    "hybrid_v2",

                    normalize_number(row["temperature_c_resilient"]),
                    normalize_number(row["dew_point_c_resilient"]),
                    normalize_number(row["relative_humidity_resilient"]),
                    normalize_number(row["wind_speed_kmh_resilient"]),
                    normalize_number(row["sea_level_pressure_hpa_resilient"]),
                )
            )

            if len(rows) >= 5000:
                conn.executemany(sql, rows)
                rows.clear()

        if rows:
            conn.executemany(sql, rows)

    conn.commit()

    count = conn.execute(
        "SELECT COUNT(*) FROM aggregation_results"
    ).fetchone()[0]

    print(f"aggregation_results rows: {count:,}")


# ============================================================
# IMPORT FINAL HYBRID V2 EVALUATION
# ============================================================

def import_evaluations(conn):
    print("\nImporting final Hybrid V2 evaluation data...")

    # --------------------------------------------------------
    # General Hybrid V2 evaluation
    # --------------------------------------------------------

    evaluation_file = RESULTS_DIR / "hybrid_v2_evaluation.csv"

    run_cursor = conn.execute(
        """
        INSERT INTO evaluation_runs (
            run_name,
            algorithm,
            dataset,
            description
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            "Hybrid V2 Evaluation",
            "hybrid_v2",
            "simulated_sensor_data",
            "Final Hybrid V2 evaluation across weather features.",
        ),
    )

    run_id = run_cursor.lastrowid

    sql = """
        INSERT INTO evaluation_metrics (
            run_id,
            feature,
            method,
            mae,
            rmse,
            r_squared,
            valid_records
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """

    with open(
        evaluation_file,
        "r",
        encoding="latin1",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        rows = []

        for row in reader:
            rows.append(
                (
                    run_id,
                    normalize_text(row["feature"]),
                    normalize_text(row["method"]),
                    normalize_number(row["mae"]),
                    normalize_number(row["rmse"]),
                    normalize_number(row["r_squared"]),
                    int(row["valid_records"])
                    if row["valid_records"] else None,
                )
            )

        if rows:
            conn.executemany(sql, rows)

    # --------------------------------------------------------
    # Fault-condition evaluation
    # --------------------------------------------------------

    fault_file = RESULTS_DIR / "hybrid_v2_fault_condition_evaluation.csv"

    sql_fault = """
        INSERT INTO fault_condition_evaluations (
            condition,
            feature,
            method,
            mae,
            rmse,
            r_squared,
            valid_records,
            condition_records
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """

    with open(
        fault_file,
        "r",
        encoding="latin1",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        rows = []

        for row in reader:
            rows.append(
                (
                    normalize_text(row["condition"]),
                    normalize_text(row["feature"]),
                    normalize_text(row["method"]),
                    normalize_number(row["mae"]),
                    normalize_number(row["rmse"]),
                    normalize_number(row["r_squared"]),
                    int(row["valid_records"])
                    if row["valid_records"] else None,
                    int(row["condition_records"])
                    if row["condition_records"] else None,
                )
            )

        if rows:
            conn.executemany(sql_fault, rows)

    conn.commit()

    metric_count = conn.execute(
        "SELECT COUNT(*) FROM evaluation_metrics"
    ).fetchone()[0]

    fault_eval_count = conn.execute(
        "SELECT COUNT(*) FROM fault_condition_evaluations"
    ).fetchone()[0]

    print(f"evaluation_metrics rows: {metric_count:,}")
    print(
        f"fault_condition_evaluations rows: "
        f"{fault_eval_count:,}"
    )


# ============================================================
# DATABASE VERIFICATION
# ============================================================

def verify_database(conn):
    print("\n" + "=" * 60)
    print("DATABASE VERIFICATION")
    print("=" * 60)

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

    for table in tables:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"{table:35} {count:,}")

    print("\nRunning integrity check...")

    result = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    print(f"SQLite integrity check: {result}")

    print("\nDatabase location:")
    print(DB_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("EDGE AI PROJECT - DATABASE BUILD")
    print("=" * 60)

    print(f"\nDatabase: {DB_PATH}")

    if DB_PATH.exists():
        print("\nExisting database detected.")
        print("The build process will recreate its tables.")
        print("Existing SQLite data in this database will be replaced.")

        answer = input("\nContinue? [y/N]: ").strip().lower()

        if answer != "y":
            print("Cancelled.")
            return

    conn = connect_database()

    try:
        print("\nCreating database schema...")
        create_schema(conn)

        import_weather_reference(conn)
        import_simulated_sensor_data(conn)
        import_anomaly_results(conn)
        import_aggregation_results(conn)
        import_evaluations(conn)

        verify_database(conn)

    finally:
        conn.close()

    print("\n" + "=" * 60)
    print("DATABASE BUILD COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()