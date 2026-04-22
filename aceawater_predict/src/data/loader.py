"""Data loader for ACEA water prediction datasets.

Design principle: one function handles all datasets through configuration.

Processing pipeline:
1. Load CSV and parse dates
2. Clean data (drop columns, handle zeros as missing)
3. Impute missing values
4. Add features (seasonality, transformations)
5. Select final feature set
"""

import pandas as pd
from pathlib import Path

from .configs import DatasetConfig, get_config
from .cleaning import clean_dataset
from .feature import add_seasonality, process_features


def load_dataset(
    name: str,
    data_dir: str | Path | None = None,
    config: DatasetConfig | None = None,
) -> pd.DataFrame:
    """Load and preprocess a dataset by name.

    Args:
        name: Dataset name (e.g., 'auser', 'doganella')
        data_dir: Root directory containing CSV files
        config: Optional config override (uses registry if None)

    Returns:
        Preprocessed DataFrame with Date index

    Example:
        >>> df = load_dataset('auser')
        >>> df = load_dataset('doganella', data_dir='/path/to/data')
    """
    if config is None:
        config = get_config(name)

    if data_dir is None:
        data_dir = Path(__file__).parent.parent.parent
    else:
        data_dir = Path(data_dir)

    csv_path = data_dir / config.path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            f"Current data_dir: {data_dir}"
        )

    df = _load_csv(csv_path, config)
    df = clean_dataset(df, config)
    df = add_seasonality(df)
    df = process_features(df, config)

    return df


def _load_csv(path: Path, config: DatasetConfig) -> pd.DataFrame:
    """Load CSV with date parsing."""
    df = pd.read_csv(path)

    if config.date_col in df.columns:
        df[config.date_col] = pd.to_datetime(
            df[config.date_col],
            format=config.date_format,
            errors='coerce',
        )
        df = df.set_index(config.date_col)
        df = df.sort_index()

    return df


def load_all_datasets(
    data_dir: str | Path | None = None,
    names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load all or a subset of datasets.

    Args:
        data_dir: Root directory containing CSV files
        names: Optional list of dataset names to load (None = all)

    Returns:
        Dictionary mapping dataset name to processed DataFrame
    """
    from .configs import DATASET_CONFIGS

    if names is None:
        names = list(DATASET_CONFIGS.keys())

    return {name: load_dataset(name, data_dir) for name in names}
