"""Feature engineering for ACEA water prediction.

Feature engineering pipeline:
1. Seasonality: Add season indicator based on month
2. Volume transformation: Apply arcsinh transformation to volume columns
   (handles extreme values better than log for negative numbers)
3. Feature selection: Return only configured feature columns

Key decisions documented:
- arcsinh transformation: Volume values can be negative (drawdown).
  arcsinh(x/2)/log(10) compresses large values while preserving
  negative values and zeros. This was empirically selected based
  on visualization of volume distributions.
- Season encoding: 1=Spring (Mar-May), 2=Summer (Jun-Aug),
  3=Autumn (Sep-Nov), 4=Winter (Dec-Feb)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .configs import DatasetConfig


def add_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Add season indicator based on month.

    Season encoding:
    - 1: Spring (March, April, May)
    - 2: Summer (June, July, August)
    - 3: Autumn (September, October, November)
    - 4: Winter (December, January, February)
    """
    df = df.copy()

    if isinstance(df.index, pd.DatetimeIndex):
        month = df.index.month
    elif 'Date' in df.columns and pd.api.types.is_datetime64_any_dtype(df['Date']):
        month = pd.to_datetime(df['Date']).month
    else:
        return df

    df['Season'] = month.map(
        lambda m: 1 if m in [3, 4, 5] else
                  2 if m in [6, 7, 8] else
                  3 if m in [9, 10, 11] else 4
    )

    return df


def transform_volumes(df: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
    """Apply arcsinh transformation to volume columns.

    Formula: arcsinh(x/2) / log(10)

    This transformation:
    - Handles negative values (volume can be negative during drawdown)
    - Compresses large values
    - Preserves zeros
    """
    df = df.copy()

    for col in config.volume_transform:
        if col in df.columns:
            df[col] = np.arcsinh(df[col] / 2) / np.log(10)

    return df


def process_features(df: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
    """Apply all feature engineering steps.

    Args:
        df: Input DataFrame (typically after cleaning)
        config: Dataset configuration

    Returns:
        DataFrame with engineered features
    """
    df = df.copy()

    # 1. Transform volume columns
    if config.volume_transform:
        df = transform_volumes(df, config)

    # 2. Select final feature columns if configured
    if config.feature_cols:
        # Ensure all configured feature columns exist
        available_features = [c for c in config.feature_cols if c in df.columns]
        missing_features = set(config.feature_cols) - set(available_features)
        if missing_features:
            raise ValueError(
                f"Configured features not found in DataFrame: {missing_features}"
            )
        return df[config.feature_cols + config.target_cols]

    return df


def normalize(
    df: pd.DataFrame | np.ndarray,
    scaler: MinMaxScaler | None = None,
    fit: bool = True,
) -> tuple[np.ndarray, MinMaxScaler]:
    """Normalize features using MinMaxScaler.

    Args:
        df: Input DataFrame or ndarray
        scaler: Existing scaler to use for transform only
        fit: If True, fit the scaler; if False, only transform

    Returns:
        Tuple of (normalized ndarray, fitted scaler)
    """
    if scaler is None:
        scaler = MinMaxScaler()

    if fit:
        normalized = scaler.fit_transform(df)
    else:
        normalized = scaler.transform(df)

    return np.array(normalized), scaler


def create_sliding_features(
    df: pd.DataFrame,
    windows: list[int] = [7, 14, 30],
) -> pd.DataFrame:
    """Add sliding window statistics for each numeric column.

    For each window size, computes rolling mean and std.
    This captures short-term trends and volatility.

    Args:
        df: Input DataFrame
        windows: List of window sizes in days

    Returns:
        DataFrame with additional sliding window features
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        for window in windows:
            df[f'{col}_ma{window}'] = df[col].rolling(window=window, min_periods=1).mean()
            df[f'{col}_std{window}'] = df[col].rolling(window=window, min_periods=1).std()

    return df
