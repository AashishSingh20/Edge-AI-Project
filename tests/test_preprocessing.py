import pandas as pd
import pytest

from src.preprocessing.preprocess import preprocess_sensor_data


def create_valid_sensor_data():
    """Create a small valid sensor dataset for testing."""

    return pd.DataFrame({
        "timestamp": [
            "2026-01-01 02:00:00",
            "2026-01-01 01:00:00",
            "2026-01-01 01:00:00",
        ],
        "sensor_id": [
            "sensor_2",
            "sensor_2",
            "sensor_1",
        ],
        "temperature_c": [
            22.0,
            21.0,
            20.5,
        ],
        "dew_point_c": [
            12.0,
            11.0,
            10.5,
        ],
        "relative_humidity": [
            60.0,
            61.0,
            62.0,
        ],
        "wind_speed_kmh": [
            5.0,
            4.0,
            3.0,
        ],
        "sea_level_pressure_hpa": [
            1012.0,
            1013.0,
            1014.0,
        ],
    })


def test_valid_sensor_data_is_accepted():
    data = create_valid_sensor_data()

    result = preprocess_sensor_data(data)

    assert not result.empty
    assert len(result) == len(data)


def test_timestamp_is_converted_to_datetime():
    data = create_valid_sensor_data()

    result = preprocess_sensor_data(data)

    assert pd.api.types.is_datetime64_any_dtype(
        result["timestamp"]
    )


def test_sensor_data_is_sorted_chronologically():
    data = create_valid_sensor_data()

    result = preprocess_sensor_data(data)

    expected_timestamps = [
        pd.Timestamp("2026-01-01 01:00:00"),
        pd.Timestamp("2026-01-01 01:00:00"),
        pd.Timestamp("2026-01-01 02:00:00"),
    ]

    assert result["timestamp"].tolist() == expected_timestamps


def test_same_timestamp_is_sorted_by_sensor_id():
    data = create_valid_sensor_data()

    result = preprocess_sensor_data(data)

    first_two_sensor_ids = result[
        result["timestamp"]
        == pd.Timestamp("2026-01-01 01:00:00")
    ]["sensor_id"].tolist()

    assert first_two_sensor_ids == [
        "sensor_1",
        "sensor_2",
    ]


def test_original_dataframe_is_not_modified():
    data = create_valid_sensor_data()
    original = data.copy(deep=True)

    preprocess_sensor_data(data)

    pd.testing.assert_frame_equal(
        data,
        original
    )


def test_missing_required_column_raises_error():
    data = create_valid_sensor_data()

    data = data.drop(
        columns=["temperature_c"]
    )

    with pytest.raises(ValueError):
        preprocess_sensor_data(data)