'''anomaly_detector.py
    │
    ├── peer consensus
    ├── residual calculation
    ├── residual statistics
    ├── drift detection
    └── detection result '''

import numpy as np
import pandas as pd


def calculate_peer_consensus(
    data: pd.DataFrame,
    feature: str
) -> pd.DataFrame:
    """
    Calculate peer consensus and residual for every sensor.

    Peer consensus is the median of all OTHER sensors at the
    same timestamp. The current sensor is excluded from its
    own consensus.

    Returns:
        DataFrame with:
        timestamp
        sensor_id
        sensor_value
        peer_consensus
        residual
    """

    required_columns = {
        "timestamp",
        "sensor_id",
        feature
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = data.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    pivot = df.pivot(
        index="timestamp",
        columns="sensor_id",
        values=feature
    )

    residual_frames = []

    for sensor_id in pivot.columns:

        sensor_values = pivot[sensor_id]

        peer_values = pivot.drop(
            columns=sensor_id
        )

        peer_consensus = peer_values.median(
            axis=1,
            skipna=True
        )

        residual = (
            sensor_values
            - peer_consensus
        )

        sensor_result = pd.DataFrame({
            "timestamp": pivot.index,
            "sensor_id": sensor_id,
            "sensor_value": sensor_values.values,
            "peer_consensus": peer_consensus.values,
            "residual": residual.values
        })

        residual_frames.append(sensor_result)

    result = pd.concat(
        residual_frames,
        ignore_index=True
    )

    return result.sort_values(
        ["timestamp", "sensor_id"]
    ).reset_index(drop=True)


def detect_observable_drift(
    residual_data: pd.DataFrame,
    window_size: int = 10,
    min_normalized_change: float = 1.0,
    min_r_squared: float = 0.20
) -> pd.DataFrame:
    """
    Detect persistent observable drift from sensor-vs-peer residuals.

    The detector does NOT use ground-truth labels.

    Detection is based on:
        1. Residual trend
        2. Trend consistency (R²)
        3. Residual magnitude relative to robust scale
        4. Direction consistency of the observed residual trend

    Parameters:
        residual_data:
            Output of calculate_peer_consensus().

        window_size:
            Number of consecutive observations used for trend analysis.

        min_normalized_change:
            Minimum residual change relative to robust residual scale.

        min_r_squared:
            Minimum R² required for a consistent trend.

    Returns:
        DataFrame containing detection evidence for each
        sensor-feature observation where sufficient history exists.
    """

    required_columns = {
        "timestamp",
        "sensor_id",
        "residual"
    }

    missing_columns = required_columns - set(residual_data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = residual_data.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values(
        ["sensor_id", "timestamp"]
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # Robust residual scale
    #
    # Same basic MAD idea used in S2.20.
    # ---------------------------------------------------------

    residual_median = df["residual"].median()

    residual_mad = (
        df["residual"] - residual_median
    ).abs().median()

    residual_scale = max(
        float(residual_mad),
        1e-9
    )

    detection_records = []

    # ---------------------------------------------------------
    # Analyze each sensor independently.
    # ---------------------------------------------------------

    for sensor_id, sensor_df in df.groupby(
        "sensor_id"
    ):

        sensor_df = sensor_df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        residuals = sensor_df["residual"].to_numpy(
            dtype=float
        )

        for end_index in range(
            window_size - 1,
            len(sensor_df)
        ):

            start_index = (
                end_index
                - window_size
                + 1
            )

            window = residuals[
                start_index:end_index + 1
            ]

            # Skip windows containing insufficient
            # numerical observations.
            if not np.isfinite(window).all():
                continue

            x = np.arange(
                len(window),
                dtype=float
            )

            # -------------------------------------------------
            # Linear residual trend
            # -------------------------------------------------

            slope, intercept = np.polyfit(
                x,
                window,
                1
            )

            predicted = (
                slope * x
                + intercept
            )

            ss_res = np.sum(
                (window - predicted) ** 2
            )

            ss_tot = np.sum(
                (window - np.mean(window)) ** 2
            )

            if ss_tot > 0:
                r_squared = (
                    1
                    - ss_res / ss_tot
                )
            else:
                r_squared = 0.0

            # -------------------------------------------------
            # Observed residual change
            # -------------------------------------------------

            first_residual = window[0]
            last_residual = window[-1]

            observed_change = (
                last_residual
                - first_residual
            )

            normalized_change = (
                abs(observed_change)
                / residual_scale
            )

            # -------------------------------------------------
            # Runtime direction consistency
            #
            # Unlike S2 ground-truth evaluation, there is no
            # expected direction available here.
            #
            # We therefore check whether the overall change
            # agrees with the fitted residual trend.
            # -------------------------------------------------

            if observed_change == 0 or slope == 0:

                direction_consistent = False

            else:

                direction_consistent = (
                    np.sign(observed_change)
                    == np.sign(slope)
                )

            # -------------------------------------------------
            # Observable drift decision
            # -------------------------------------------------

            detected = (
                direction_consistent
                and normalized_change
                    >= min_normalized_change
                and r_squared
                    >= min_r_squared
            )

            row = sensor_df.iloc[end_index]

            detection_records.append({

                "timestamp":
                    row["timestamp"],

                "sensor_id":
                    sensor_id,

                "residual":
                    last_residual,

                "residual_scale":
                    residual_scale,

                "normalized_change":
                    normalized_change,

                "residual_slope":
                    slope,

                "r_squared":
                    r_squared,

                "direction_consistent":
                    direction_consistent,

                "observable_drift_detected":
                    detected
            })

    return pd.DataFrame(
        detection_records
    )


def analyze_sensor_anomalies(
    data: pd.DataFrame,
    features: list[str],
    window_size: int = 10,
    min_normalized_change: float = 1.0,
    min_r_squared: float = 0.20
) -> pd.DataFrame:
    """
    Run peer-consensus residual analysis and observable
    drift detection for all requested features.

    This is the main entry point for the anomaly detector.
    """

    all_results = []

    for feature in features:

        residual_data = calculate_peer_consensus(
            data,
            feature
        )

        detection_data = detect_observable_drift(
            residual_data,
            window_size=window_size,
            min_normalized_change=min_normalized_change,
            min_r_squared=min_r_squared
        )

        if detection_data.empty:
            continue

        detection_data["feature"] = feature

        all_results.append(
            detection_data
        )

    if not all_results:

        return pd.DataFrame(
            columns=[
                "timestamp",
                "sensor_id",
                "feature",
                "residual",
                "residual_scale",
                "normalized_change",
                "residual_slope",
                "r_squared",
                "direction_consistent",
                "observable_drift_detected"
            ]
        )

    return pd.concat(
        all_results,
        ignore_index=True
    )