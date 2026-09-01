import numpy as np
import pandas as pd
import pytest

from src.simulation.sensor_simulator import (
    SENSOR_FEATURES,
    simulate_sensor_network,
)

from src.simulation.fault_injection import (
    inject_sensor_4_spikes,
    inject_sensor_5_missing_data,
    create_faulted_sensor_network,
)


def create_reference_data():
    """
    Create a small reference weather dataset for simulation tests.
    """

    timestamps = pd.date_range(
        "2026-01-01",
        periods=20,
        freq="h",
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "temperature_c": np.linspace(20, 22, 20),
        "dew_point_c": np.linspace(10, 12, 20),
        "relative_humidity": np.linspace(60, 65, 20),
        "wind_speed_kmh": np.linspace(5, 7, 20),
        "sea_level_pressure_hpa": np.linspace(
            1010,
            1012,
            20,
        ),
    })


def create_sensor_network():
    """
    Create a deterministic simulated sensor network.
    """

    reference_data = create_reference_data()

    return simulate_sensor_network(
        reference_data,
        random_seed=42,
    )


def test_sensor_network_contains_five_sensors():
    data = create_sensor_network()

    sensor_ids = set(
        data["sensor_id"].unique()
    )

    assert sensor_ids == {
        "sensor_1",
        "sensor_2",
        "sensor_3",
        "sensor_4",
        "sensor_5",
    }


def test_sensor_network_contains_required_features():
    data = create_sensor_network()

    for feature in SENSOR_FEATURES:
        assert feature in data.columns


def test_sensor_network_has_expected_record_count():
    data = create_sensor_network()

    # 20 timestamps × 5 sensors
    assert len(data) == 100


def test_sensor_3_shows_gradual_drift():
    data = create_sensor_network()

    sensor_3 = data[
        data["sensor_id"] == "sensor_3"
    ].sort_values("timestamp")

    first_temperature = sensor_3.iloc[0][
        "temperature_c"
    ]

    last_temperature = sensor_3.iloc[-1][
        "temperature_c"
    ]

    # Sensor 3 receives a positive gradual drift,
    # so its final value should be substantially
    # above its initial value.
    assert last_temperature > first_temperature


def test_simulation_is_reproducible():
    reference_data = create_reference_data()

    first = simulate_sensor_network(
        reference_data,
        random_seed=42,
    )

    second = simulate_sensor_network(
        reference_data,
        random_seed=42,
    )

    pd.testing.assert_frame_equal(
        first.reset_index(drop=True),
        second.reset_index(drop=True),
    )


def test_sensor_4_spike_injection_creates_fault_metadata():
    data = create_sensor_network()

    result = inject_sensor_4_spikes(
        data,
        fault_rate=0.5,
        random_seed=42,
    )

    sensor_4 = result[
        result["sensor_id"] == "sensor_4"
    ]

    assert sensor_4["fault_injected"].any()

    assert (
        sensor_4.loc[
            sensor_4["fault_injected"],
            "faulty_features"
        ]
        .str.len()
        .gt(0)
        .all()
    )


def test_sensor_4_faults_do_not_mark_other_sensors():
    data = create_sensor_network()

    result = inject_sensor_4_spikes(
        data,
        fault_rate=0.5,
        random_seed=42,
    )

    non_sensor_4 = result[
        result["sensor_id"] != "sensor_4"
    ]

    assert not non_sensor_4[
        "fault_injected"
    ].any()


def test_sensor_5_missing_data_becomes_nan():
    data = create_sensor_network()

    result = inject_sensor_5_missing_data(
        data,
        isolated_missing_rate=0.5,
        number_of_gaps=0,
        random_seed=42,
    )

    sensor_5 = result[
        result["sensor_id"] == "sensor_5"
    ]

    missing_rows = sensor_5[
        sensor_5["missing_reading"]
    ]

    assert not missing_rows.empty

    for feature in SENSOR_FEATURES:
        assert missing_rows[
            feature
        ].isna().all()


def test_sensor_5_communication_gaps_are_marked():
    data = create_sensor_network()

    result = inject_sensor_5_missing_data(
        data,
        isolated_missing_rate=0.0,
        number_of_gaps=2,
        gap_length_range=(3, 3),
        random_seed=42,
    )

    sensor_5 = result[
        result["sensor_id"] == "sensor_5"
    ]

    gap_rows = sensor_5[
        sensor_5["communication_gap"]
    ]

    assert not gap_rows.empty

    assert gap_rows[
        "missing_reading"
    ].all()

    for feature in SENSOR_FEATURES:
        assert gap_rows[
            feature
        ].isna().all()


def test_other_sensors_are_not_made_missing():
    data = create_sensor_network()

    result = inject_sensor_5_missing_data(
        data,
        isolated_missing_rate=0.5,
        number_of_gaps=2,
        gap_length_range=(3, 3),
        random_seed=42,
    )

    other_sensors = result[
        result["sensor_id"] != "sensor_5"
    ]

    for feature in SENSOR_FEATURES:
        assert not other_sensors[
            feature
        ].isna().any()


def test_complete_faulted_network_contains_metadata():
    data = create_sensor_network()

    result = create_faulted_sensor_network(
        data,
        sensor_4_fault_rate=0.5,
        sensor_5_isolated_missing_rate=0.2,
        sensor_5_number_of_gaps=2,
        sensor_5_gap_length_range=(3, 3),
    )

    required_metadata = {
        "fault_injected",
        "faulty_features",
        "isolated_missing",
        "communication_gap",
        "missing_reading",
    }

    assert required_metadata.issubset(
        result.columns
    )


def test_invalid_sensor_4_fault_rate_is_rejected():
    data = create_sensor_network()

    with pytest.raises(ValueError):
        inject_sensor_4_spikes(
            data,
            fault_rate=1.5,
        )


def test_invalid_sensor_5_missing_rate_is_rejected():
    data = create_sensor_network()

    with pytest.raises(ValueError):
        inject_sensor_5_missing_data(
            data,
            isolated_missing_rate=-0.1,
        )