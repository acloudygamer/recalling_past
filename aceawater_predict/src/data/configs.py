"""Dataset configurations for ACEA water prediction.

Each dataset has unique characteristics:
- Aquifer: groundwater depth prediction, multiple target wells
- Lake: reservoir level forecasting
- River: water flow prediction
- Water Spring: spring discharge prediction

Key design decisions documented here to maintain consistency across the project.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class DatasetConfig:
    """Configuration for a single dataset."""

    name: str
    path: str
    date_format: str = '%d/%m/%Y'

    # Target columns (what we want to predict)
    target_cols: list[str] = field(default_factory=list)

    # Columns where 0 should be treated as missing
    zero_as_missing: list[str] = field(default_factory=list)

    # Columns to drop during preprocessing
    drop_cols: list[str] = field(default_factory=list)

    # Selected feature columns (after correlation analysis)
    feature_cols: list[str] = field(default_factory=list)

    # Volume columns requiring arcsinh transformation
    volume_transform: list[str] = field(default_factory=list)

    # Missing value imputation method
    imputation_method: Literal['interpolate', 'rf', 'drop'] = 'interpolate'

    # Date column name
    date_col: str = 'Date'


# =============================================================================
# Aquifer Datasets
# =============================================================================

AUSER_CONFIG = DatasetConfig(
    name='auser',
    path='acea-water-prediction/Aquifer_Auser.csv',
    target_cols=[
        'Depth_to_Groundwater_LT2',
        'Depth_to_Groundwater_SAL',
        'Depth_to_Groundwater_CoS',
    ],
    zero_as_missing=[
        'Depth_to_Groundwater_LT2',
        'Depth_to_Groundwater_SAL',
        'Depth_to_Groundwater_CoS',
    ],
    drop_cols=[
        # Low correlation rainfall stations
        'Rainfall_Gallicano',
        'Rainfall_Pontetetto',
        'Rainfall_Orentano',
        'Rainfall_Borgo_a_Mozzano',
        'Rainfall_Piaggione',
        'Rainfall_Fabbriche_di_Vallico',
        # Temperature stations with high correlation (keep Lucca only)
        'Temperature_Monte_Serra',
        'Temperature_Orentano',
        'Temperature_Ponte_a_Moriano',
        # Volume columns with issues
        'Volume_CC1',
        'Volume_CSA',
        # Low correlation groundwater wells
        'Depth_to_Groundwater_PAG',
        'Depth_to_Groundwater_DIEC',
        # Hydrometry with more missing values
        'Hydrometry_Piaggione',
    ],
    feature_cols=[
        'Rainfall_Monte_Serra',
        'Rainfall_Croce_Arcana',
        'Rainfall_Tereglio_Coreglia_Antelminelli',
        'Temperature_Lucca_Orto_Botanico',
        'Volume_POL',
        'Volume_CC2',
        'Volume_CSAL',
        'Hydrometry_Monte_S_Quirico',
        'Season',
    ],
    volume_transform=['Volume_POL', 'Volume_CC2', 'Volume_CSAL'],
    imputation_method='interpolate',
)


DOGANELLA_CONFIG = DatasetConfig(
    name='doganella',
    path='acea-water-prediction/Aquifer_Doganella.csv',
    target_cols=[
        'Depth_to_Groundwater_Pozzo_1',
        'Depth_to_Groundwater_Pozzo_2',
        'Depth_to_Groundwater_Pozzo_3',
        'Depth_to_Groundwater_Pozzo_4',
        'Depth_to_Groundwater_Pozzo_5',
        'Depth_to_Groundwater_Pozzo_6',
        'Depth_to_Groundwater_Pozzo_7',
        'Depth_to_Groundwater_Pozzo_8',
        'Depth_to_Groundwater_Pozzo_9',
    ],
    zero_as_missing=[],
    drop_cols=[
        # Temperature with high correlation (keep Monteporzio only)
        'Temperature_Velletri',
        # Rainfall with issues
        'Rainfall_Velletri',
    ],
    feature_cols=[
        'Rainfall_Monteporzio',
        'Temperature_Monteporzio',
        'Season',
    ],
    volume_transform=[],
    imputation_method='interpolate',
)


LUCO_CONFIG = DatasetConfig(
    name='luco',
    path='acea-water-prediction/Aquifer_Luco.csv',
    target_cols=[
        'Depth_to_Groundwater_Podere_Casetta',
        'Depth_to_Groundwater_Pozzo_1',
        'Depth_to_Groundwater_Pozzo_3',
        'Depth_to_Groundwater_Pozzo_4',
    ],
    zero_as_missing=[],
    drop_cols=[],
    feature_cols=[],
    volume_transform=[],
    imputation_method='interpolate',
)


PETRIGNANO_CONFIG = DatasetConfig(
    name='petrignano',
    path='acea-water-prediction/Aquifer_Petrignano.csv',
    target_cols=[
        'Depth_to_Groundwater_P24',
        'Depth_to_Groundwater_P25',
    ],
    zero_as_missing=[],
    drop_cols=[],
    feature_cols=[],
    volume_transform=[],
    imputation_method='interpolate',
)


# =============================================================================
# Lake Dataset
# =============================================================================

BILANCINO_CONFIG = DatasetConfig(
    name='bilancino',
    path='acea-water-prediction/Lake_Bilancino.csv',
    target_cols=[
        'Lake_Level',
        'Flow_Rate',
    ],
    zero_as_missing=[],
    drop_cols=[],
    feature_cols=[],
    volume_transform=[],
    imputation_method='interpolate',
)


# =============================================================================
# River Dataset
# =============================================================================

ARNO_CONFIG = DatasetConfig(
    name='arno',
    path='acea-water-prediction/River_Arno.csv',
    target_cols=['Hydrometry_Nave_di_Rosano'],
    zero_as_missing=[],
    drop_cols=[],
    feature_cols=[],
    volume_transform=[],
    imputation_method='interpolate',
)


# =============================================================================
# Water Spring Datasets
# =============================================================================

AMIATA_CONFIG = DatasetConfig(
    name='amiata',
    path='acea-water-prediction/Water_Spring_Amiata.csv',
    target_cols=[
        'Flow_Rate_Bugnano',
        'Flow_Rate_Arbure',
        'Flow_Rate_Ermicciolo',
        'Flow_Rate_Galleria_Alta',
    ],
    zero_as_missing=[],
    drop_cols=[],
    feature_cols=[],
    volume_transform=[],
    imputation_method='interpolate',
)


LUPA_CONFIG = DatasetConfig(
    name='lupa',
    path='acea-water-prediction/Water_Spring_Lupa.csv',
    target_cols=['Flow_Rate'],
    zero_as_missing=[],
    drop_cols=[],
    feature_cols=[],
    volume_transform=[],
    imputation_method='interpolate',
)


CANNELTO_CONFIG = DatasetConfig(
    name='canneto',
    path='acea-water-prediction/Water_Spring_Madonna_di_Canneto.csv',
    target_cols=['Flow_Rate'],
    zero_as_missing=[],
    drop_cols=[],
    feature_cols=[],
    volume_transform=[],
    imputation_method='interpolate',
)


# =============================================================================
# Registry
# =============================================================================

DATASET_CONFIGS = {
    'auser': AUSER_CONFIG,
    'doganella': DOGANELLA_CONFIG,
    'luco': LUCO_CONFIG,
    'petrignano': PETRIGNANO_CONFIG,
    'bilancino': BILANCINO_CONFIG,
    'arno': ARNO_CONFIG,
    'amiata': AMIATA_CONFIG,
    'lupa': LUPA_CONFIG,
    'canneto': CANNELTO_CONFIG,
}


def get_config(name: str) -> DatasetConfig:
    """Get dataset configuration by name."""
    if name not in DATASET_CONFIGS:
        available = ', '.join(DATASET_CONFIGS.keys())
        raise ValueError(f"Unknown dataset: '{name}'. Available: {available}")
    return DATASET_CONFIGS[name]
