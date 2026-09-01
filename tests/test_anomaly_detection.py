import pandas as pd

from src.anomaly_detection.anomaly_detector import (
    calculate_peer_consensus,
    detect_observable_drift,
)


def create_test_sensor_data():
    """
    Create a small controlled dataset.

    Four sensors remain stable around 25°C.
    Sensor 5 gradually drifts upward.
    """

    timestamps = pd.date_range(
        "2026-01-01",
        periods=15,
        freq="h"
    )

    data = []

    for i, timestamp in enumerate(timestamps):

        sensor_values = [
            25.0,               # sensor_1
            25.1,               # sensor_2
            24.9,               # sensor_3
            25.0,               # sensor_4
            25.0 + (i * 0.4),   # sensor_5: gradual drift
        ]

        for sensor_number, value in enumerate(
            sensor_values,
            start=1
        ):
            data.append({
                "timestamp": timestamp,
                "sensor_id": f"sensor_{sensor_number}",
                "temperature_c": value,
            })

    return pd.DataFrame(data)


def test_peer_consensus_excludes_current_sensor():
    """
    Verify that a sensor is not included in its own
    peer-consensus calculation.
    """

    data = create_test_sensor_data()

    result = calculate_peer_consensus(
        data,
        "temperature_c"
    )

    sensor_5 = result[
        result["sensor_id"] == "sensor_5"
    ]

    first_record = sensor_5.iloc[0]

    # Peers are 25.0, 25.1, 24.9 and 25.0.
    # Their median is 25.0.
    assert first_record["peer_consensus"] == 25.0

    # Sensor 5 is also 25.0 at the first timestamp.
    assert first_record["residual"] == 0.0


def test_peer_consensus_residual_increases_during_drift():
    """
    Verify that the residual increases as sensor 5
    gradually moves away from its peers.
    """

    data = create_test_sensor_data()

    result = calculate_peer_consensus(
        data,
        "temperature_c"
    )

    sensor_5 = result[
        result["sensor_id"] == "sensor_5"
    ].sort_values("timestamp")

    first_residual = sensor_5.iloc[0]["residual"]
    last_residual = sensor_5.iloc[-1]["residual"]

    assert first_residual == 0.0
    assert last_residual > first_residual


def test_observable_drift_is_detected():
    """
    Verify that persistent sensor drift is detected
    using observable residual behaviour.
    """

    data = create_test_sensor_data()

    residual_data = calculate_peer_consensus(
        data,
        "temperature_c"
    )

    detection_data = detect_observable_drift(
        residual_data,
        window_size=10,
        min_normalized_change=1.0,
        min_r_squared=0.20,
    )

    sensor_5 = detection_data[
        detection_data["sensor_id"] == "sensor_5"
    ]

    assert not sensor_5.empty

    assert sensor_5[
        "observable_drift_detected"
    ].any()


def test_detection_output_contains_required_fields():
    """
    Verify that the detector returns all information
    required by the future reliability module.
    """

    data = create_test_sensor_data()

    residual_data = calculate_peer_consensus(
        data,
        "temperature_c"
    )

    detection_data = detect_observable_drift(
        residual_data,
        window_size=10,
    )

    required_columns = {
        "timestamp",
        "sensor_id",
        "residual",
        "residual_scale",
        "normalized_change",
        "residual_slope",
        "r_squared",
        "direction_consistent",
        "observable_drift_detected",
    }

    assert required_columns.issubset(
        detection_data.columns
    )