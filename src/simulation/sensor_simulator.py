import numpy as np
import pandas as pd


SENSOR_FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


SENSOR_NOISE = {
    "sensor_1": {
        "temperature_c": 0.1,
        "dew_point_c": 0.1,
        "relative_humidity": 0.5,
        "wind_speed_kmh": 0.2,
        "sea_level_pressure_hpa": 0.2,
    },
    "sensor_2": {
        "temperature_c": 0.3,
        "dew_point_c": 0.3,
        "relative_humidity": 1.5,
        "wind_speed_kmh": 0.5,
        "sea_level_pressure_hpa": 0.5,
    },
    "sensor_3": {
        "temperature_c": 0.15,
        "dew_point_c": 0.15,
        "relative_humidity": 0.7,
        "wind_speed_kmh": 0.3,
        "sea_level_pressure_hpa": 0.3,
    },
    "sensor_4": {
        "temperature_c": 0.2,
        "dew_point_c": 0.2,
        "relative_humidity": 1.0,
        "wind_speed_kmh": 0.4,
        "sea_level_pressure_hpa": 0.4,
    },
    "sensor_5": {
        "temperature_c": 0.2,
        "dew_point_c": 0.2,
        "relative_humidity": 1.0,
        "wind_speed_kmh": 0.4,
        "sea_level_pressure_hpa": 0.4,
    },
}


SENSOR_3_MAX_DRIFT = {
    "temperature_c": 2.0,
    "dew_point_c": 2.0,
    "relative_humidity": 8.0,
    "wind_speed_kmh": 3.0,
    "sea_level_pressure_hpa": 3.0,
}


def prepare_simulation_base(
    reference_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare the complete environmental reference signal
    used by the simulated sensors.

    Missing weather values are filled using time-based
    interpolation followed by forward/backward filling.

    The input DataFrame is not modified.
    """

    required_columns = [
        "timestamp",
        *SENSOR_FEATURES,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in reference_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    base = reference_data[
        required_columns
    ].copy()

    base["timestamp"] = pd.to_datetime(
        base["timestamp"],
        errors="raise",
    )

    base = (
        base
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    base = base.set_index("timestamp")

    base[SENSOR_FEATURES] = (
        base[SENSOR_FEATURES]
        .interpolate(method="time")
        .ffill()
        .bfill()
    )

    return base.reset_index()


def apply_physical_constraints(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply the same basic physical constraints used
    in Notebook 03.

    Relative humidity:
        [0, 100]

    Wind speed:
        >= 0
    """

    result = data.copy()

    result["relative_humidity"] = (
        result["relative_humidity"]
        .clip(0, 100)
    )

    result["wind_speed_kmh"] = (
        result["wind_speed_kmh"]
        .clip(lower=0)
    )

    return result


def simulate_sensor(
    simulation_base: pd.DataFrame,
    sensor_id: str,
    random_generator: np.random.Generator,
    apply_drift: bool = False,
) -> pd.DataFrame:
    """
    Generate one simulated sensor from the reference signal.

    Gaussian measurement noise follows the values used
    in Notebook 03.

    If apply_drift=True, the Sensor 3 gradual drift
    increases linearly from zero to the configured
    maximum drift.
    """

    if sensor_id not in SENSOR_NOISE:
        raise ValueError(
            f"Unknown sensor_id: {sensor_id}"
        )

    result = simulation_base.copy()

    n_samples = len(result)

    if n_samples == 0:
        result["sensor_id"] = sensor_id
        return result

    if apply_drift:
        drift_factor = np.linspace(
            0,
            1,
            n_samples
        )
    else:
        drift_factor = np.zeros(n_samples)

    for feature in SENSOR_FEATURES:

        noise = random_generator.normal(
            loc=0,
            scale=SENSOR_NOISE[sensor_id][feature],
            size=n_samples,
        )

        gradual_drift = (
            drift_factor
            * SENSOR_3_MAX_DRIFT[feature]
            if apply_drift
            else 0.0
        )

        result[feature] = (
            result[feature]
            + noise
            + gradual_drift
        )

    result = apply_physical_constraints(
        result
    )

    result["sensor_id"] = sensor_id

    return result


def simulate_sensor_network(
    reference_data: pd.DataFrame,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate the five-sensor simulated network.

    Sensor 1:
        High-reliability sensor.

    Sensor 2:
        Moderate measurement noise.

    Sensor 3:
        Gradual calibration drift.

    Sensor 4:
        Normal noisy sensor.
        Spike faults are injected separately.

    Sensor 5:
        Normal noisy sensor.
        Missing/communication faults are injected separately.

    Returns:
        Combined sensor DataFrame.
    """

    simulation_base = prepare_simulation_base(
        reference_data
    )

    rng = np.random.default_rng(
        random_seed
    )

    sensor_dataframes = []

    for sensor_id in [
        "sensor_1",
        "sensor_2",
        "sensor_3",
        "sensor_4",
        "sensor_5",
    ]:

        sensor_data = simulate_sensor(
            simulation_base=simulation_base,
            sensor_id=sensor_id,
            random_generator=rng,
            apply_drift=(sensor_id == "sensor_3"),
        )

        sensor_dataframes.append(
            sensor_data
        )

    result = pd.concat(
        sensor_dataframes,
        ignore_index=True,
    )

    return result.sort_values(
        ["timestamp", "sensor_id"]
    ).reset_index(drop=True)