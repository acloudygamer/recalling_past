"""PyTorch Dataset and sequence creation for time series prediction.

Prediction task design (critical for model validity):
- Input: [x_{t-seq_length+1}, ..., x_t] - historical window
- Output: [x_{t+1}, ..., x_{t+forecast_horizon}] - future window

Key constraint: During inference, we can only use information available
at time t. This means we cannot use future features (rainfall, temperature)
that would not be known in a real forecasting scenario.

Train/inference consistency: The model must use the same input format
during training and inference. Using future features during training but
not having them during inference is a common mistake that leads to
poor real-world performance.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from .feature import normalize


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series sequences.

    Args:
        data: DataFrame with features and targets
        seq_length: Length of input sequence (history window)
        forecast_horizon: Number of steps to predict ahead
        target_cols: Column names for target variables
        feature_cols: Column names for input features
        normalize_data: Whether to normalize data
    """

    def __init__(
        self,
        data: np.ndarray,
        seq_length: int = 30,
        forecast_horizon: int = 1,
        target_indices: list[int] | None = None,
        feature_indices: list[int] | None = None,
        normalize_data: bool = True,
    ):
        self.seq_length = seq_length
        self.forecast_horizon = forecast_horizon
        self.target_indices = target_indices
        self.feature_indices = feature_indices
        self.normalize_data = normalize_data

        # Normalize if requested
        if normalize_data:
            self.data, self.scaler = normalize(data)
        else:
            self.scaler = None
            self.data = data.values if hasattr(data, 'values') else np.array(data)

        # Create sequences
        self.sequences, self.targets = create_sequences(
            self.data,
            seq_length=seq_length,
            forecast_horizon=forecast_horizon,
            target_indices=target_indices,
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.FloatTensor(self.sequences[idx])
        y = torch.FloatTensor(self.targets[idx])
        return x, y


def create_sequences(
    data: np.ndarray,
    seq_length: int = 30,
    forecast_horizon: int = 1,
    target_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create input/output sequences for time series prediction.

    Input: [x_{t-seq_length+1}, ..., x_t] - all features
    Output: [target_{t+1}, ..., target_{t+forecast_horizon}]

    Args:
        data: 2D array (time_steps x features)
        seq_length: Length of input sequence
        forecast_horizon: Number of future steps to predict
        target_indices: Indices of target columns (if None, uses first column)

    Returns:
        Tuple of (sequences, targets)
        - sequences: (num_samples, seq_length, num_features)
        - targets: (num_samples, forecast_horizon) or (num_samples, forecast_horizon, num_targets)
    """
    sequences = []
    targets = []

    if target_indices is None:
        target_indices = [0]

    num_samples = len(data) - seq_length - forecast_horizon + 1

    for i in range(num_samples):
        # Input: all features from seq_length history
        seq_start = i
        seq_end = i + seq_length
        seq = data[seq_start:seq_end]

        # Output: target columns at forecast horizon
        target_start = seq_end
        target_end = target_start + forecast_horizon
        target = data[target_start:target_end, target_indices]

        sequences.append(seq)
        targets.append(target)

    return np.array(sequences), np.array(targets)


def create_direct_sequences(
    data: np.ndarray,
    seq_length: int = 30,
    forecast_horizon: int = 7,
    target_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sequences for direct multi-step prediction.

    This variant creates one output per forecast step, allowing separate
    prediction of each horizon step. Output shape: (num_samples, forecast_horizon).

    Args:
        data: 2D array (time_steps x features)
        seq_length: Length of input sequence
        forecast_horizon: Number of future steps to predict
        target_indices: Indices of target columns

    Returns:
        Tuple of (X, y) where X is (num_samples, seq_length, num_features)
        and y is (num_samples, forecast_horizon)
    """
    return create_sequences(
        data,
        seq_length=seq_length,
        forecast_horizon=forecast_horizon,
        target_indices=target_indices,
    )


def split_time_aware(
    data: np.ndarray | list,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split data respecting time order (no shuffling).

    Args:
        data: Array to split
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing

    Returns:
        Tuple of (train, val, test) arrays

    Raises:
        ValueError: If ratios don't sum to 1.0
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")

    n = len(data)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train = data[:train_end]
    val = data[train_end:val_end]
    test = data[val_end:]

    return train, val, test
