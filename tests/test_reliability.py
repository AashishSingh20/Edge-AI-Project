import pandas as pd
import pytest

from src.reliability.reliability_score import (
    calculate_fixed_reliability,
    calculate_adaptive_reliability,
    apply_adaptive_reliability,
    apply_adaptive_weights_to_sensor_data,
)


def test_fixed_reliability_for_normal_sensor():
    data = pd.DataFrame({
        "cross_sensor_anomaly": [False],
        "gradual_drift": [False],
        "availability_status": ["available"],
    })

    result = calculate_fixed_reliability(data)

    assert result.loc[0, "reliability_weight"] == 1.0


def test_fixed_reliability_for_gradual_drift():
    data = pd.DataFrame({
        "cross_sensor_anomaly": [False],
        "gradual_drift": [True],
        "availability_status": ["available"],
    })

    result = calculate_fixed_reliability(data)

    assert result.loc[0, "reliability_weight"] == 0.4


def test_fixed_reliability_for_anomaly():
    data = pd.DataFrame({
        "cross_sensor_anomaly": [True],
        "gradual_drift": [False],
        "availability_status": ["available"],
    })

    result = calculate_fixed_reliability(data)

    assert result.loc[0, "reliability_weight"] == 0.0


def test_fixed_reliability_for_unavailable_sensor():
    data = pd.DataFrame({
        "cross_sensor_anomaly": [False],
        "gradual_drift": [False],
        "availability_status": ["unavailable"],
    })

    result = calculate_fixed_reliability(data)

    assert result.loc[0, "reliability_weight"] == 0.0


def test_adaptive_reliability_zero_severity():
    weight = calculate_adaptive_reliability(
        severity=0,
        alpha=0.1,
        min_weight=0.2,
        max_weight=1.0,
    )

    assert weight == 1.0


def test_adaptive_reliability_decreases_with_severity():
    low_severity = calculate_adaptive_reliability(
        severity=1,
        alpha=0.1,
    )

    high_severity = calculate_adaptive_reliability(
        severity=10,
        alpha=0.1,
    )

    assert high_severity < low_severity


def test_alpha_zero_keeps_maximum_weight():
    weight = calculate_adaptive_reliability(
        severity=100,
        alpha=0.0,
        min_weight=0.2,
        max_weight=1.0,
    )

    assert weight == 1.0


def test_adaptive_reliability_respects_minimum_weight():
    weight = calculate_adaptive_reliability(
        severity=1000,
        alpha=0.1,
        min_weight=0.2,
        max_weight=1.0,
    )

    assert weight == 0.2


def test_adaptive_reliability_respects_maximum_weight():
    weight = calculate_adaptive_reliability(
        severity=0,
        alpha=0.1,
        min_weight=0.2,
        max_weight=1.0,
    )

    assert weight <= 1.0


def test_negative_severity_is_treated_as_zero():
    negative_weight = calculate_adaptive_reliability(
        severity=-10,
        alpha=0.1,
    )

    zero_weight = calculate_adaptive_reliability(
        severity=0,
        alpha=0.1,
    )

    assert negative_weight == zero_weight


def test_invalid_alpha_is_rejected():
    with pytest.raises(ValueError):
        calculate_adaptive_reliability(
            severity=5,
            alpha=-0.1,
        )


def test_invalid_weight_bounds_are_rejected():
    with pytest.raises(ValueError):
        calculate_adaptive_reliability(
            severity=5,
            min_weight=0.8,
            max_weight=0.2,
        )


def test_adaptive_reliability_uses_detector_output():
    detection_data = pd.DataFrame({
        "sensor_id": ["sensor_1", "sensor_2"],
        "feature": ["temperature_c", "temperature_c"],
        "normalized_change": [0.0, 10.0],
        "observable_drift_detected": [False, True],
    })

    result = apply_adaptive_reliability(
        detection_data,
        alpha=0.1,
        min_weight=0.2,
        max_weight=1.0,
    )

    # No detected drift → full reliability.
    assert result.loc[0, "adaptive_reliability_weight"] == 1.0

    # Detected drift → reduced reliability.
    assert result.loc[1, "adaptive_reliability_weight"] < 1.0

def test_apply_adaptive_weights_to_sensor_data_applies_weight_inside_event():
    sensor_data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 01:00:00",
            "2026-01-01 02:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_1",
            "sensor_1",
        ],
        "temperature_c": [
            20.0,
            21.0,
            22.0,
        ],
        "reliability_weight": [
            0.8,
            0.8,
            0.8,
        ],
    })

    detected_events = pd.DataFrame({
        "sensor_id": [
            "sensor_1",
        ],
        "feature": [
            "temperature_c",
        ],
        "start_timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
        ]),
        "end_timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
        ]),
        "adaptive_reliability_weight": [
            0.5,
        ],
    })

    result = apply_adaptive_weights_to_sensor_data(
        sensor_data,
        detected_events,
    )

    # Outside event
    assert result.loc[
        0,
        "adaptive_reliability_weight"
    ] == 0.8

    # Inside event
    assert result.loc[
        1,
        "adaptive_reliability_weight"
    ] == 0.4

    # Outside event
    assert result.loc[
        2,
        "adaptive_reliability_weight"
    ] == 0.8


def test_adaptive_event_only_affects_matching_sensor():
    sensor_data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
            "2026-01-01 01:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_2",
        ],
        "temperature_c": [
            20.0,
            21.0,
        ],
        "reliability_weight": [
            0.8,
            0.8,
        ],
    })

    detected_events = pd.DataFrame({
        "sensor_id": [
            "sensor_1",
        ],
        "feature": [
            "temperature_c",
        ],
        "start_timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
        ]),
        "end_timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
        ]),
        "adaptive_reliability_weight": [
            0.5,
        ],
    })

    result = apply_adaptive_weights_to_sensor_data(
        sensor_data,
        detected_events,
    )

    assert result.loc[
        0,
        "adaptive_reliability_weight"
    ] == 0.4

    assert result.loc[
        1,
        "adaptive_reliability_weight"
    ] == 0.8


def test_adaptive_event_only_affects_matching_feature():
    sensor_data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
        ],
        "temperature_c": [
            20.0,
        ],
        "relative_humidity": [
            60.0,
        ],
        "reliability_weight": [
            0.8,
        ],
    })

    detected_events = pd.DataFrame({
        "sensor_id": [
            "sensor_1",
        ],
        "feature": [
            "temperature_c",
        ],
        "start_timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
        ]),
        "end_timestamp": pd.to_datetime([
            "2026-01-01 01:00:00",
        ]),
        "adaptive_reliability_weight": [
            0.5,
        ],
    })

    result = apply_adaptive_weights_to_sensor_data(
        sensor_data,
        detected_events,
    )

    # The event targets temperature only.
    assert result.loc[
        0,
        "adaptive_reliability_weight"
    ] == 0.4


def test_no_detected_events_keeps_fixed_reliability():
    sensor_data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 01:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_1",
        ],
        "temperature_c": [
            20.0,
            21.0,
        ],
        "reliability_weight": [
            0.8,
            0.4,
        ],
    })

    detected_events = pd.DataFrame(
        columns=[
            "sensor_id",
            "feature",
            "start_timestamp",
            "end_timestamp",
            "adaptive_reliability_weight",
        ]
    )

    result = apply_adaptive_weights_to_sensor_data(
        sensor_data,
        detected_events,
    )

    assert result[
        "adaptive_reliability_weight"
    ].tolist() == [
        0.8,
        0.4,
    ]

    assert not result[
        "adaptive_drift_detected"
    ].any()