import numpy as np
import pandas as pd

from src.aggregation.resilient_aggregation import (
    resilient_aggregate,
    adaptive_resilient_aggregate,
    combine_adaptive_weights,
)


def create_basic_sensor_data():
    """Create a small dataset with three sensors."""

    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_2",
            "sensor_3",
        ],
        "temperature_c": [
            20.0,
            20.0,
            30.0,
        ],
        "reliability_weight": [
            1.0,
            1.0,
            0.0,
        ],
    })


def test_resilient_aggregation_ignores_zero_weight_sensor():
    data = create_basic_sensor_data()

    result = resilient_aggregate(
        data,
        "temperature_c"
    )

    # Sensor 3 has zero reliability, so its 30°C
    # reading must not influence the result.
    assert result.iloc[0] == 20.0


def test_reliability_weight_changes_aggregation():
    data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_2",
        ],
        "temperature_c": [
            20.0,
            30.0,
        ],
        "reliability_weight": [
            1.0,
            0.5,
        ],
    })

    result = resilient_aggregate(
        data,
        "temperature_c"
    )

    expected = (
        (20.0 * 1.0) +
        (30.0 * 0.5)
    ) / (
        1.0 + 0.5
    )

    assert np.isclose(
        result.iloc[0],
        expected
    )


def test_missing_sensor_value_gets_zero_effective_weight():
    data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_2",
        ],
        "temperature_c": [
            20.0,
            np.nan,
        ],
        "reliability_weight": [
            1.0,
            1.0,
        ],
    })

    result = resilient_aggregate(
        data,
        "temperature_c"
    )

    # Missing sensor 2 must not affect the result.
    assert result.iloc[0] == 20.0


def test_zero_total_weight_returns_nan():
    data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_2",
        ],
        "temperature_c": [
            20.0,
            30.0,
        ],
        "reliability_weight": [
            0.0,
            0.0,
        ],
    })

    result = resilient_aggregate(
        data,
        "temperature_c"
    )

    assert pd.isna(result.iloc[0])


def test_adaptive_weights_are_combined_with_fixed_reliability():
    data = pd.DataFrame({
        "sensor_id": [
            "sensor_1",
            "sensor_2",
        ],
        "reliability_weight": [
            1.0,
            0.4,
        ],
        "adaptive_reliability_weight": [
            0.5,
            0.5,
        ],
    })

    result = combine_adaptive_weights(data)

    assert result.loc[
        0,
        "adaptive_reliability_weight"
    ] == 0.5

    assert result.loc[
        1,
        "adaptive_reliability_weight"
    ] == 0.2


def test_adaptive_aggregation_uses_adaptive_weights():
    data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_2",
        ],
        "temperature_c": [
            20.0,
            30.0,
        ],
        "adaptive_reliability_weight": [
            1.0,
            0.5,
        ],
    })

    result = adaptive_resilient_aggregate(
        data,
        "temperature_c"
    )

    expected = (
        (20.0 * 1.0) +
        (30.0 * 0.5)
    ) / (
        1.0 + 0.5
    )

    assert np.isclose(
        result.iloc[0],
        expected
    )


def test_aggregation_preserves_multiple_timestamps():
    data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:00:00",
            "2026-01-01 01:00:00",
            "2026-01-01 01:00:00",
        ]),
        "sensor_id": [
            "sensor_1",
            "sensor_2",
            "sensor_1",
            "sensor_2",
        ],
        "temperature_c": [
            20.0,
            30.0,
            25.0,
            35.0,
        ],
        "reliability_weight": [
            1.0,
            1.0,
            1.0,
            1.0,
        ],
    })

    result = resilient_aggregate(
        data,
        "temperature_c"
    )

    assert len(result) == 2

    assert np.isclose(
        result.iloc[0],
        25.0
    )

    assert np.isclose(
        result.iloc[1],
        30.0
    )