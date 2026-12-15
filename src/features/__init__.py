"""Feature cleaning, engineering, and fold-fitted preprocessing."""

from src.features.builders import (
    BASE_SET,
    CATEGORICAL,
    DATE_FEATURES,
    DECEMBER_SET,
    FEATURE_REGISTRY,
    GEO_FEATURES,
    MAIN_ONLY_SOURCES,
    MAIN_SET,
    MARKET_FEATURES,
    WEIGHT_FEATURES,
    FeatureSet,
    FeatureSpec,
    build_features,
)
from src.features.cleaning import (
    add_market_index_indicator,
    clean_frame,
    clean_weight,
    validate_cleaned,
)
from src.features.preprocessor import FoldPreprocessor

__all__ = [
    "BASE_SET",
    "CATEGORICAL",
    "DATE_FEATURES",
    "DECEMBER_SET",
    "FEATURE_REGISTRY",
    "FeatureSet",
    "FeatureSpec",
    "FoldPreprocessor",
    "GEO_FEATURES",
    "MAIN_ONLY_SOURCES",
    "MAIN_SET",
    "MARKET_FEATURES",
    "WEIGHT_FEATURES",
    "add_market_index_indicator",
    "build_features",
    "clean_frame",
    "clean_weight",
    "validate_cleaned",
]
