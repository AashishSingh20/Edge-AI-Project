import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "sensor_id",
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


def preprocess_sensor_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and prepare sensor data for the Edge AI pipeline.
    """

    # Check required columns
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Work on a copy so the original DataFrame is not modified
    processed_df = df.copy()

    # Convert timestamp to datetime
    processed_df["timestamp"] = pd.to_datetime(
        processed_df["timestamp"],
        errors="raise"
    )

    # Sort sensor readings chronologically
    processed_df = processed_df.sort_values(
        ["timestamp", "sensor_id"]
    ).reset_index(drop=True)

    return processed_df