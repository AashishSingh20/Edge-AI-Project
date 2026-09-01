import numpy as np
import pandas as pd


def resilient_aggregate(
    data: pd.DataFrame,
    feature: str,
    weight_column: str = "reliability_weight"
) -> pd.Series:
    """
    Calculate reliability-weighted resilient aggregation.

    Each sensor contributes according to its reliability weight.
    Missing feature values receive zero effective weight.

    Parameters
    ----------
    data : pandas.DataFrame
        Sensor data containing timestamp, feature, and reliability weight.

    feature : str
        Weather feature to aggregate.

    weight_column : str
        Column containing sensor reliability weights.

    Returns
    -------
    pandas.Series
        One aggregated value per timestamp.
    """

    required_columns = {
        "timestamp",
        feature,
        weight_column
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = data.copy()

    available = df[feature].notna()

    # Missing sensor readings must not contribute.
    effective_weight = df[weight_column].where(
        available,
        0.0
    )

    weighted_value = (
        df[feature].fillna(0.0)
        * effective_weight
    )

    grouped = pd.DataFrame({
        "weighted_value": weighted_value,
        "effective_weight": effective_weight
    }).groupby(
        df["timestamp"]
    ).sum()

    # Avoid division by zero when no sensor can contribute.
    resilient_result = (
        grouped["weighted_value"]
        /
        grouped["effective_weight"].replace(
            0.0,
            np.nan
        )
    )

    resilient_result.name = (
        f"{feature}_resilient"
    )

    return resilient_result


def adaptive_resilient_aggregate(
    data: pd.DataFrame,
    feature: str
) -> pd.Series:
    """
    Calculate adaptive resilient aggregation.

    The input must contain the final
    'adaptive_reliability_weight'.

    Missing feature values receive zero effective weight.

    Parameters
    ----------
    data : pandas.DataFrame
        Sensor data containing timestamp, feature, and
        adaptive_reliability_weight.

    feature : str
        Weather feature to aggregate.

    Returns
    -------
    pandas.Series
        One adaptive resilient value per timestamp.
    """

    return resilient_aggregate(
        data=data,
        feature=feature,
        weight_column="adaptive_reliability_weight"
    )


def combine_adaptive_weights(
    data: pd.DataFrame
) -> pd.DataFrame:
    """
    Combine established fixed reliability with the
    detector-derived adaptive reliability factor.

    Final adaptive reliability:

        fixed reliability × adaptive factor

    This follows the validated S2.21C design.

    Expected columns:
        reliability_weight
        adaptive_reliability_weight
    """

    required_columns = {
        "reliability_weight",
        "adaptive_reliability_weight"
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = data.copy()

    result["adaptive_reliability_weight"] = (
        result["reliability_weight"].astype(float)
        *
        result["adaptive_reliability_weight"].astype(float)
    )

    return result