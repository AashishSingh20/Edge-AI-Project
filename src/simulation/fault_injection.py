import numpy as np
import pandas as pd


SENSOR_FEATURES = [
    "temperature_c",
    "dew_point_c",
    "relative_humidity",
    "wind_speed_kmh",
    "sea_level_pressure_hpa",
]


SENSOR_4_SPIKE_RANGES = {
    "temperature_c": (5.0, 10.0),
    "dew_point_c": (5.0, 10.0),
    "relative_humidity": (15.0, 30.0),
    "wind_speed_kmh": (10.0, 25.0),
    "sea_level_pressure_hpa": (8.0, 15.0),
}


def inject_sensor_4_spikes(
    sensor_data: pd.DataFrame,
    fault_rate: float = 0.005,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Inject intermittent spike faults into Sensor 4.

    The implementation follows Notebook 03:

        fault_rate = 0.005

    Each selected timestamp receives a spike in
    one or two randomly selected weather features.

    Wind speed spikes are positive.
    Other feature spikes can be positive or negative.
    """

    if not 0 <= fault_rate <= 1:
        raise ValueError(
            "fault_rate must be between 0 and 1."
        )

    required_columns = [
        "timestamp",
        "sensor_id",
        *SENSOR_FEATURES,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in sensor_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    result = sensor_data.copy()

    sensor_mask = (
        result["sensor_id"] == "sensor_4"
    )

    sensor_indices = result.index[
        sensor_mask
    ].to_numpy()

    n_samples = len(sensor_indices)

    n_faults = int(
        n_samples * fault_rate
    )

    result["fault_injected"] = False

    result["faulty_features"] = ""

    if n_faults == 0:
        return result

    rng = np.random.default_rng(
        random_seed
    )

    fault_positions = rng.choice(
        n_samples,
        size=n_faults,
        replace=False,
    )

    for position in fault_positions:

        row_index = sensor_indices[position]

        n_affected_features = rng.integers(
            1,
            3,
        )

        affected_features = rng.choice(
            SENSOR_FEATURES,
            size=n_affected_features,
            replace=False,
        )

        for feature in affected_features:

            min_spike, max_spike = (
                SENSOR_4_SPIKE_RANGES[feature]
            )

            spike_magnitude = rng.uniform(
                min_spike,
                max_spike,
            )

            if feature == "wind_speed_kmh":

                spike = spike_magnitude

            else:

                direction = rng.choice(
                    [-1, 1]
                )

                spike = (
                    direction
                    * spike_magnitude
                )

            result.loc[
                row_index,
                feature
            ] += spike

        result.loc[
            row_index,
            "fault_injected"
        ] = True

        result.loc[
            row_index,
            "faulty_features"
        ] = ",".join(
            affected_features
        )

    # Preserve the physical constraints used
    # by Notebook 03.
    result["relative_humidity"] = (
        result["relative_humidity"]
        .clip(0, 100)
    )

    result["wind_speed_kmh"] = (
        result["wind_speed_kmh"]
        .clip(lower=0)
    )

    return result


def inject_sensor_5_missing_data(
    sensor_data: pd.DataFrame,
    isolated_missing_rate: float = 0.003,
    number_of_gaps: int = 100,
    gap_length_range: tuple[int, int] = (3, 12),
    random_seed: int = 123,
) -> pd.DataFrame:
    """
    Inject Sensor 5 missing readings and communication gaps.

    Follows Notebook 03:

        isolated missing rate = 0.003
        communication gaps   = 100
        gap length            = 3 to 12 readings

    All weather features become NaN when the sensor
    is unavailable.
    """

    if not 0 <= isolated_missing_rate <= 1:
        raise ValueError(
            "isolated_missing_rate must be between 0 and 1."
        )

    if number_of_gaps < 0:
        raise ValueError(
            "number_of_gaps cannot be negative."
        )

    min_gap, max_gap = gap_length_range

    if min_gap < 1 or min_gap > max_gap:
        raise ValueError(
            "Invalid gap_length_range."
        )

    required_columns = [
        "timestamp",
        "sensor_id",
        *SENSOR_FEATURES,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in sensor_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    result = sensor_data.copy()

    sensor_mask = (
        result["sensor_id"] == "sensor_5"
    )

    sensor_indices = result.index[
        sensor_mask
    ].to_numpy()

    n_samples = len(sensor_indices)

    result["isolated_missing"] = False
    result["communication_gap"] = False
    result["missing_reading"] = False

    if n_samples == 0:
        return result

    rng = np.random.default_rng(
        random_seed
    )

    # ---------------------------------------------------------
    # Isolated missing readings
    # ---------------------------------------------------------

    n_isolated = int(
        n_samples * isolated_missing_rate
    )

    if n_isolated > 0:

        isolated_positions = rng.choice(
            n_samples,
            size=n_isolated,
            replace=False,
        )

        isolated_indices = sensor_indices[
            isolated_positions
        ]

        result.loc[
            isolated_indices,
            "isolated_missing"
        ] = True

    # ---------------------------------------------------------
    # Communication gaps
    # ---------------------------------------------------------

    gap_positions = []

    if n_samples >= min_gap:

        for _ in range(number_of_gaps):

            gap_length = rng.integers(
                min_gap,
                max_gap + 1,
            )

            if gap_length >= n_samples:
                gap_start_position = 0
                gap_length = n_samples
            else:
                gap_start_position = rng.integers(
                    0,
                    n_samples - gap_length,
                )

            positions = np.arange(
                gap_start_position,
                gap_start_position + gap_length,
            )

            gap_positions.extend(
                positions.tolist()
            )

    if gap_positions:

        gap_positions = np.unique(
            gap_positions
        )

        gap_indices = sensor_indices[
            gap_positions
        ]

        result.loc[
            gap_indices,
            "communication_gap"
        ] = True

    # ---------------------------------------------------------
    # Combined missing state
    # ---------------------------------------------------------

    result["missing_reading"] = (
        result["isolated_missing"]
        |
        result["communication_gap"]
    )

    # Sensor unavailable → all weather readings become NaN.
    unavailable_indices = result.index[
        (
            result["sensor_id"] == "sensor_5"
        )
        &
        result["missing_reading"]
    ]

    result.loc[
        unavailable_indices,
        SENSOR_FEATURES
    ] = np.nan

    return result


def add_common_sensor_metadata(
    sensor_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Ensure every sensor record has the common metadata
    used throughout the project.
    """

    result = sensor_data.copy()

    if "fault_injected" not in result.columns:
        result["fault_injected"] = False

    if "faulty_features" not in result.columns:
        result["faulty_features"] = ""

    if "isolated_missing" not in result.columns:
        result["isolated_missing"] = False

    if "communication_gap" not in result.columns:
        result["communication_gap"] = False

    if "missing_reading" not in result.columns:
        result["missing_reading"] = False

    return result


def create_faulted_sensor_network(
    sensor_data: pd.DataFrame,
    sensor_4_fault_rate: float = 0.005,
    sensor_5_isolated_missing_rate: float = 0.003,
    sensor_5_number_of_gaps: int = 100,
    sensor_5_gap_length_range: tuple[int, int] = (3, 12),
) -> pd.DataFrame:
    """
    Apply the validated Sensor 4 and Sensor 5 fault scenarios
    to an already simulated sensor network.
    """

    result = add_common_sensor_metadata(
        sensor_data
    )

    result = inject_sensor_4_spikes(
        result,
        fault_rate=sensor_4_fault_rate,
    )

    result = inject_sensor_5_missing_data(
        result,
        isolated_missing_rate=(
            sensor_5_isolated_missing_rate
        ),
        number_of_gaps=(
            sensor_5_number_of_gaps
        ),
        gap_length_range=(
            sensor_5_gap_length_range
        ),
    )

    return result.sort_values(
        ["timestamp", "sensor_id"]
    ).reset_index(drop=True)