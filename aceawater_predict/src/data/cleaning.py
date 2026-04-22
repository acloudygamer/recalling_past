"""Data cleaning functions for ACEA water prediction.

Cleaning pipeline:
1. Drop configured columns
2. Replace zeros with NaN (for specific columns)
3. Impute missing values based on configured method

Key decisions documented:
- Zero as missing: Groundwater depth of 0 is physically impossible,
  indicating missing sensor data (e.g., Depth_to_Groundwater_LT2 in Auser)
- Imputation: Linear interpolation is primary method as it preserves
  temporal structure better than forward/back fill for this dataset
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .configs import DatasetConfig


def clean_dataset(df: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
    """Apply all cleaning steps to a dataset.

    Args:
        df: Input DataFrame
        config: Dataset configuration

    Returns:
        Cleaned DataFrame
    """
    df = df.copy()

    # 1. Drop configured columns
    if config.drop_cols:
        existing_drops = [c for c in config.drop_cols if c in df.columns]
        if existing_drops:
            df = df.drop(columns=existing_drops)

    # 2. Replace zeros with NaN (for columns where 0 = missing)
    if config.zero_as_missing:
        for col in config.zero_as_missing:
            if col in df.columns:
                df[col] = df[col].replace(0, np.nan)

    # 3. Impute missing values
    df = impute_missing(df, config)

    # 4. Handle infinite values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    return df


def impute_missing(df: pd.DataFrame, config: DatasetConfig) -> pd.DataFrame:
    """Impute missing values based on configured method.

    Args:
        df: DataFrame with potential missing values
        config: Dataset configuration with imputation_method

    Returns:
        DataFrame with imputed values
    """
    method = config.imputation_method

    if method == 'interpolate':
        return _impute_interpolate(df)
    elif method == 'rf':
        return _impute_random_forest(df)
    elif method == 'drop':
        return df.dropna()
    else:
        raise ValueError(f"Unknown imputation method: {method}")


def _impute_interpolate(df: pd.DataFrame) -> pd.DataFrame:
    """Impute using linear interpolation, then forward/back fill edges."""
    df = df.copy()

    # Remove rows with NaT in index before interpolation
    if df.index.isna().any():
        df = df[~df.index.isna()]

    # Linear interpolation within time series
    df = df.interpolate(method='time')

    # Forward fill then backward fill for remaining edges
    df = df.ffill().bfill()

    return df


def _impute_random_forest(df: pd.DataFrame) -> pd.DataFrame:
    """Impute using RandomForestRegressor for each column with missing values.

    This method uses other features to predict missing values, which can be
    more accurate when there are strong correlations between features.

    Note: This is slower than interpolation but can preserve relationships.
    """
    df = df.copy()
    columns_with_na = df.columns[df.isna().any()].tolist()

    for col in columns_with_na:
        if df[col].isna().all():
            continue

        missing_mask = df[col].isna()
        if not missing_mask.any():
            continue

        # Prepare training data
        train_df = df[~missing_mask].copy()
        predict_df = df[missing_mask].copy()

        # Feature columns: all columns except target
        feature_cols = [c for c in df.columns if c != col]

        # Remove feature columns that have any missing values in training set
        valid_features = [
            c for c in feature_cols
            if not train_df[c].isna().any()
        ]

        if not valid_features:
            # Fallback to interpolation if no valid features
            df[col] = df[col].interpolate(method='time').ffill().bfill()
            continue

        X_train = train_df[valid_features]
        y_train = train_df[col]

        X_pred = predict_df[valid_features]

        # Train and predict
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        df.loc[missing_mask, col] = model.predict(X_pred)

    return df
