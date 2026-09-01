import numpy as np
import pandas as pd


DEFAULT_ALPHA = 0.10
DEFAULT_MIN_WEIGHT = 0.20
DEFAULT_MAX_WEIGHT = 1.00


def calculate_fixed_reliability(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Calculate the established fixed reliability weight.

    Reliability rules:
        normal              -> 1.0
        gradual drift       -> 0.4
        cross-sensor fault  -> 0.0
        unavailable         -> 0.0

    The function expects the corresponding anomaly/fault
    information to already be present in the input data.
    """

    df = data.copy()

    required_columns = {
        "cross_sensor_anomaly",
        "gradual_drift",
        "availability_status"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df["reliability_weight"] = 1.0

    # Unavailable readings cannot contribute.
    unavailable_mask = (
        df["availability_status"]
        .astype(str)
        .str.lower()
        != "available"
    )

    df.loc[
        unavailable_mask,
        "reliability_weight"
    ] = 0.0

    # Cross-sensor anomalies receive zero reliability.
    anomaly_mask = (
        df["cross_sensor_anomaly"]
        .fillna(False)
        .astype(bool)
    )

    df.loc[
        anomaly_mask,
        "reliability_weight"
    ] = 0.0

    # Gradual drift receives reduced but non-zero reliability.
    drift_mask = (
        df["gradual_drift"]
        .fillna(False)
        .astype(bool)
    )

    df.loc[
        drift_mask & ~anomaly_mask & ~unavailable_mask,
        "reliability_weight"
    ] = 0.4

    return df


def calculate_adaptive_reliability(
    severity,
    alpha: float = DEFAULT_ALPHA,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT
) -> float:
    """
    Calculate adaptive reliability from observable severity.

    Formula:

        weight = 1 / (1 + alpha * severity)

    The resulting weight is bounded between min_weight
    and max_weight.

    Ground-truth labels are not required.
    """

    if alpha < 0:
        raise ValueError(
            "alpha must be non-negative."
        )

    if min_weight < 0 or max_weight > 1:
        raise ValueError(
            "Reliability weights must lie within [0, 1]."
        )

    if min_weight > max_weight:
        raise ValueError(
            "min_weight cannot exceed max_weight."
        )

    severity = float(severity)

    if not np.isfinite(severity):
        raise ValueError(
            "severity must be finite."
        )

    if severity < 0:
        severity = 0.0

    weight = 1.0 / (
        1.0 + alpha * severity
    )

    weight = np.clip(
        weight,
        min_weight,
        max_weight
    )

    return float(weight)


def apply_adaptive_reliability(
    detection_data: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT
) -> pd.DataFrame:
    """
    Convert observable drift detection evidence into
    adaptive reliability weights.

    Expected detection columns:
        sensor_id
        feature
        normalized_change
        observable_drift_detected

    Only observable detector output is used.
    """

    df = detection_data.copy()

    required_columns = {
        "sensor_id",
        "feature",
        "normalized_change",
        "observable_drift_detected"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df["adaptive_reliability_weight"] = 1.0

    detected_mask = (
        df["observable_drift_detected"]
        .fillna(False)
        .astype(bool)
    )

    df.loc[
        detected_mask,
        "adaptive_reliability_weight"
    ] = df.loc[
        detected_mask,
        "normalized_change"
    ].apply(
        lambda severity: calculate_adaptive_reliability(
            severity,
            alpha=alpha,
            min_weight=min_weight,
            max_weight=max_weight
        )
    )

    return df

def apply_adaptive_weights_to_sensor_data(
    sensor_data: pd.DataFrame,
    detected_events: pd.DataFrame
) -> pd.DataFrame:
    """
    Apply observable detector-derived adaptive reliability
    to the corresponding sensor readings over detected
    event intervals.

    Parameters
    ----------
    sensor_data : pandas.DataFrame
        Sensor observations containing:
            timestamp
            sensor_id
            weather feature columns
            reliability_weight

    detected_events : pandas.DataFrame
        Observable detected events containing:
            sensor_id
            feature
            start_timestamp
            end_timestamp
            adaptive_reliability_weight

        Only detector-confirmed events should be supplied.

    Returns
    -------
    pandas.DataFrame
        Copy of sensor_data with:
            adaptive_reliability_weight
            adaptive_drift_detected

    Notes
    -----
    Ground-truth fault labels are intentionally not used.
    """

    required_sensor_columns = {
        "timestamp",
        "sensor_id",
        "reliability_weight"
    }

    required_event_columns = {
        "sensor_id",
        "feature",
        "start_timestamp",
        "end_timestamp",
        "adaptive_reliability_weight"
    }

    missing_sensor_columns = (
        required_sensor_columns
        - set(sensor_data.columns)
    )

    if missing_sensor_columns:
        raise ValueError(
            "Missing required sensor columns: "
            f"{sorted(missing_sensor_columns)}"
        )

    missing_event_columns = (
        required_event_columns
        - set(detected_events.columns)
    )

    if missing_event_columns:
        raise ValueError(
            "Missing required event columns: "
            f"{sorted(missing_event_columns)}"
        )

    result = sensor_data.copy()

    events = detected_events.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"],
        errors="raise"
    )

    events["start_timestamp"] = pd.to_datetime(
        events["start_timestamp"],
        errors="raise"
    )

    events["end_timestamp"] = pd.to_datetime(
        events["end_timestamp"],
        errors="raise"
    )

    result["adaptive_reliability_weight"] = (
        result["reliability_weight"].astype(float)
    )

    result["adaptive_drift_detected"] = False

    # Only detector-derived events supplied to this function
    # are used. No ground-truth labels are consulted.
    for _, event in events.iterrows():

        sensor_id = event["sensor_id"]
        feature = event["feature"]

        start_time = event["start_timestamp"]
        end_time = event["end_timestamp"]

        adaptive_weight = float(
            event["adaptive_reliability_weight"]
        )

        if feature not in result.columns:
            raise ValueError(
                f"Feature '{feature}' is not present "
                "in sensor_data."
            )

        if not np.isfinite(adaptive_weight):
            raise ValueError(
                "adaptive_reliability_weight must be finite."
            )

        if adaptive_weight < 0:
            raise ValueError(
                "adaptive_reliability_weight cannot be negative."
            )

        mask = (
            (result["sensor_id"] == sensor_id)
            &
            (result["timestamp"] >= start_time)
            &
            (result["timestamp"] <= end_time)
            &
            result[feature].notna()
        )

        result.loc[
            mask,
            "adaptive_reliability_weight"
        ] = (
            result.loc[
                mask,
                "reliability_weight"
            ]
            * adaptive_weight
        )

        result.loc[
            mask,
            "adaptive_drift_detected"
        ] = True

    return result