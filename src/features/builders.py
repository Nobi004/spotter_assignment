"""Feature engineering for the Spotter freight-rate models.

Design rules (mandate §6):

* **Stateless and row-wise pure**: every feature is a deterministic function
  of its own row (plus the calendar). There is no fitted state here, so a
  feature can never leak information across rows or time — anything learned
  from data (imputation medians, target encodings) lives in
  :class:`src.features.preprocessor.FoldPreprocessor`, which is fit inside
  each training fold only.
* **Registry-gated**: every feature is declared in ``FEATURE_REGISTRY`` with
  its source columns, inference-time availability (``main`` vs ``december``),
  rationale, and leak note. ``build_features`` refuses undeclared features,
  so the two feature sets cannot drift apart silently (audit §7).
* The ``december`` set is exactly the ``main`` set minus features whose
  sources are absent from the December inputs (lat/lon, market_index,
  quote_signal).

Inputs must already be cleaned (``clean_frame`` / ``clean_weight``): the
weight indicators are produced by cleaning, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSet:
    """A named, ordered selection of feature columns."""

    name: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def all_columns(self) -> tuple[str, ...]:
        return self.numeric + self.categorical


# Features whose sources exist only in the development/validation files
# (absent from December inputs — audit §7).
MAIN_ONLY_SOURCES = (
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "market_index", "market_index_missing", "quote_signal",
)

# Grouped for ablation experiments (scripts/ablate_features.py).
DATE_FEATURES = ("day_of_week", "day_of_year", "month", "doy_sin", "doy_cos")
WEIGHT_FEATURES = ("weight", "log_weight", "weight_invalid", "weight_missing",
                   "distance_x_weight")
GEO_FEATURES = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")
MARKET_FEATURES = ("market_index", "market_index_missing", "quote_signal")

MAIN_NUMERIC = (
    "distance", "log_distance",
    *WEIGHT_FEATURES,
    *GEO_FEATURES,
    *MARKET_FEATURES,
    *DATE_FEATURES,
)
CATEGORICAL = ("pickup", "delivery", "equipment")

DECEMBER_NUMERIC = tuple(c for c in MAIN_NUMERIC if c not in MAIN_ONLY_SOURCES)

MAIN_SET = FeatureSet("main", MAIN_NUMERIC, CATEGORICAL)
DECEMBER_SET = FeatureSet("december", DECEMBER_NUMERIC, CATEGORICAL)
BASE_SET = FeatureSet("base", ("log_distance",), ("equipment",))


# ---------------------------------------------------------------------------
# Registry: availability / leak review for every feature (audit §6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str                      # "raw" | "derived" | "categorical"
    sources: tuple[str, ...]       # dataset columns it is computed from
    available_for: frozenset[str]  # subset of {"main", "december"}
    rationale: str
    leak_note: str


def _spec(name, kind, sources, available_for, rationale, leak_note) -> FeatureSpec:
    return FeatureSpec(
        name=name, kind=kind, sources=tuple(sources),
        available_for=frozenset(available_for),
        rationale=rationale, leak_note=leak_note,
    )


_MAIN_AND_DEC = frozenset({"main", "december"})
_MAIN_ONLY = frozenset({"main"})

FEATURE_REGISTRY: dict[str, FeatureSpec] = {
    s.name: s
    for s in [
        # -- raw, available everywhere -------------------------------------
        _spec("distance", "raw", ["distance"], _MAIN_AND_DEC,
              "Dominant price driver (corr 0.9085 with target, audit §5.5).",
              "Measured at quote time; no target information."),
        _spec("weight", "raw", ["weight"], _MAIN_AND_DEC,
              "Cleaned weight: negatives already NaN + flagged (D1).",
              "Invalid/missing weights are represented by indicators, not values."),
        _spec("pickup", "categorical", ["pickup"], _MAIN_AND_DEC,
              "Origin market; 8 validation cities unseen in train (audit §5.6).",
              "Encoded by fold-fitted smoothed target encoding; unseen -> global mean (D7)."),
        _spec("delivery", "categorical", ["delivery"], _MAIN_AND_DEC,
              "Destination market; same unseen-city handling as pickup.",
              "Encoded fold-fitted; no full-sample statistics."),
        _spec("equipment", "categorical", ["equipment"], _MAIN_AND_DEC,
              "3 levels, no unseen values (audit §5.6); price-relevant (Reefer > Flatbed > Dry Van).",
              "Encoded fold-fitted; only 3 stable levels."),
        # -- derived, available everywhere ---------------------------------
        _spec("log_distance", "derived", ["distance"], _MAIN_AND_DEC,
              "Compresses the 70-3,440 mi range; rate-per-mile decays hyperbolically (audit §5.4).",
              "Deterministic transform of an inference-time column."),
        _spec("log_weight", "derived", ["weight"], _MAIN_AND_DEC,
              "log1p of cleaned weight; right-skewed raw weight (audit §5.1).",
              "NaN where weight invalid/missing; imputed per fold downstream."),
        _spec("weight_invalid", "derived", ["weight"], _MAIN_AND_DEC,
              "Flags the 292/145 sign-error rows (audit §5.2) so the model can treat them distinctly.",
              "Boolean flag from cleaning; never carries a target value."),
        _spec("weight_missing", "derived", ["weight"], _MAIN_AND_DEC,
              "Flags the 300/165 rows with absent weight (audit §5.1).",
              "Boolean flag from cleaning."),
        _spec("distance_x_weight", "derived", ["distance", "weight"], _MAIN_AND_DEC,
              "Heavier loads cost more per mile; interaction of the two core price inputs.",
              "Deterministic; NaN follows weight NaN, imputed per fold (D17)."),
        _spec("day_of_week", "derived", ["date"], _MAIN_AND_DEC,
              "Weekday pricing rhythm (audit §4: date available in every input).",
              "Calendar function of the row's own date; no future data."),
        _spec("day_of_year", "derived", ["date"], _MAIN_AND_DEC,
              "Position in the year; the only seasonality signal available for December "
              "(no prior-year data, audit §4).",
              "Calendar function; extrapolates past the training range by construction."),
        _spec("month", "derived", ["date"], _MAIN_AND_DEC,
              "Coarse calendar split; convenient for tree splits.",
              "Calendar function of the row's own date."),
        _spec("doy_sin", "derived", ["date"], _MAIN_AND_DEC,
              "Cyclical day-of-year encoding so Dec 31 wraps near Jan 1 for linear models.",
              "Deterministic calendar function."),
        _spec("doy_cos", "derived", ["date"], _MAIN_AND_DEC,
              "Companion cycle dimension to doy_sin.",
              "Deterministic calendar function."),
        # -- main-only (sources absent from December inputs) ---------------
        _spec("pickup_lat", "raw", ["pickup_lat"], _MAIN_ONLY,
              "Origin coordinates refine lane cost within a city-coded market.",
              "NOT available for December inputs -> excluded from december set (audit §7)."),
        _spec("pickup_lon", "raw", ["pickup_lon"], _MAIN_ONLY,
              "Origin longitude; complements pickup_lat.",
              "NOT available for December inputs."),
        _spec("delivery_lat", "raw", ["delivery_lat"], _MAIN_ONLY,
              "Destination coordinates refine lane cost.",
              "NOT available for December inputs."),
        _spec("delivery_lon", "raw", ["delivery_lon"], _MAIN_ONLY,
              "Destination longitude; complements delivery_lat.",
              "NOT available for December inputs."),
        _spec("market_index", "raw", ["market_index"], _MAIN_ONLY,
              "Market condition signal present in train+validation; seasonal drift 0.93-1.30 (audit §5.8).",
              "Weak within-band target correlation (0.10) -> not a target proxy; "
              "validation range compressed vs train (monitored); absent from December inputs."),
        _spec("market_index_missing", "derived", ["market_index"], _MAIN_ONLY,
              "Flags the 374/249 rows without market_index (audit §5.1).",
              "Boolean flag; missingness not target-informative (audit §5.1)."),
        _spec("quote_signal", "raw", ["quote_signal"], _MAIN_ONLY,
              "Quote-time signal present in train+validation.",
              "Weak within-band target correlation (0.04) -> not a target proxy (audit §5.8); "
              "absent from December inputs."),
    ]
}


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_features(frame: pd.DataFrame, feature_set: FeatureSet) -> pd.DataFrame:
    """Materialize ``feature_set`` for ``frame`` (target and IDs excluded).

    The input frame must already be cleaned (``clean_frame`` for
    development/validation data, ``clean_weight`` for December inputs).
    Output columns follow ``feature_set`` order exactly.
    """
    wanted = set(feature_set.all_columns)

    undeclared = wanted - set(FEATURE_REGISTRY)
    if undeclared:
        raise ValueError(f"feature set '{feature_set.name}' declares undeclared features: {sorted(undeclared)}")

    for needed in ("weight_invalid", "weight_missing"):
        if needed in wanted and needed not in frame.columns:
            raise ValueError(
                f"input frame lacks '{needed}' — run clean_frame()/clean_weight() first"
            )
    if "market_index_missing" in wanted and "market_index_missing" not in frame.columns:
        raise ValueError(
            "input frame lacks 'market_index_missing' — run clean_frame() first"
        )

    date: pd.Series | None = None
    if wanted & set(DATE_FEATURES):
        if "date" not in frame.columns:
            raise ValueError("input frame lacks 'date' column")
        if not pd.api.types.is_datetime64_any_dtype(frame["date"]):
            date = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
        else:
            date = frame["date"]

    values: dict[str, pd.Series] = {}

    def put(name: str, computed: pd.Series) -> None:
        if name in wanted:
            values[name] = computed

    # raw passthrough
    for col in ("distance", "weight", "pickup_lat", "pickup_lon",
                "delivery_lat", "delivery_lon", "market_index", "quote_signal"):
        if col in wanted:
            if col not in frame.columns:
                raise ValueError(
                    f"feature set '{feature_set.name}' needs column '{col}', "
                    f"which this frame does not have"
                )
            values[col] = frame[col]

    # categorical passthrough
    for col in CATEGORICAL:
        if col in wanted:
            if col not in frame.columns:
                raise ValueError(
                    f"feature set '{feature_set.name}' needs column '{col}', "
                    f"which this frame does not have"
                )
            values[col] = frame[col]

    # derived numerics
    if "log_distance" in wanted:
        distance = pd.to_numeric(frame["distance"], errors="coerce")
        if not (distance > 0).all():
            raise ValueError("log_distance requires strictly positive distance")
        values["log_distance"] = np.log(distance)

    if "log_weight" in wanted:
        weight = pd.to_numeric(frame["weight"], errors="coerce")
        values["log_weight"] = np.log1p(weight)  # NaN weight -> NaN (imputed later)

    if "weight_invalid" in wanted:
        values["weight_invalid"] = frame["weight_invalid"].astype("float64")
    if "weight_missing" in wanted:
        values["weight_missing"] = frame["weight_missing"].astype("float64")
    if "market_index_missing" in wanted:
        values["market_index_missing"] = frame["market_index_missing"].astype("float64")

    if "distance_x_weight" in wanted:
        distance = pd.to_numeric(frame["distance"], errors="coerce")
        weight = pd.to_numeric(frame["weight"], errors="coerce")
        values["distance_x_weight"] = distance * weight  # NaN follows weight

    if date is not None:
        doy = date.dt.dayofyear.astype("float64")
        put("day_of_week", date.dt.dayofweek.astype("float64"))
        put("day_of_year", doy)
        put("month", date.dt.month.astype("float64"))
        put("doy_sin", np.sin(2 * np.pi * doy / 365.0))
        put("doy_cos", np.cos(2 * np.pi * doy / 365.0))

    missing = wanted - set(values)
    if missing:
        raise ValueError(
            f"feature set '{feature_set.name}': features not computed: {sorted(missing)}"
        )

    ordered = [name for name in feature_set.all_columns]
    return pd.DataFrame({name: values[name] for name in ordered}, index=frame.index)
