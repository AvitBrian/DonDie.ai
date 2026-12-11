"""The clinical features the model uses, their units and ranges, and input validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

TARGET = "DEATH_EVENT"


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    unit: str
    kind: str  # "number" or "binary"
    minimum: float
    maximum: float
    step: float
    default: float
    help: str
    group: str = "History"
    typical: tuple[float, float] | None = None

    def flag(self, value: float) -> str | None:
        """'low' or 'high' when a value sits outside the typical adult range."""
        if self.typical is None or self.kind == "binary":
            return None
        low, high = self.typical
        if value < low:
            return "low"
        if value > high:
            return "high"
        return None


FEATURES: tuple[Feature, ...] = (
    Feature(
        name="ejection_fraction", label="Ejection fraction", unit="%", kind="number",
        minimum=10, maximum=80, step=1, default=38,
        help="Share of blood the left ventricle pumps out with each beat.",
        group="Heart", typical=(50, 70),
    ),
    Feature(
        name="serum_creatinine", label="Serum creatinine", unit="mg/dL", kind="number",
        minimum=0.3, maximum=10, step=0.1, default=1.1,
        help="Kidney function marker.",
        group="Bloodwork", typical=(0.6, 1.3),
    ),
    Feature(
        name="creatinine_phosphokinase", label="Creatinine phosphokinase (CPK)", unit="mcg/L", kind="number",
        minimum=10, maximum=10000, step=1, default=250,
        help="Enzyme released when muscle, including heart muscle, is damaged.",
        group="Bloodwork", typical=(10, 120),
    ),
    Feature(
        name="platelets", label="Platelets", unit="per mL", kind="number",
        minimum=25000, maximum=900000, step=1000, default=263000,
        help="Platelet count.",
        group="Bloodwork", typical=(150000, 450000),
    ),
    Feature(
        name="age", label="Age", unit="years", kind="number",
        minimum=18, maximum=110, step=1, default=60,
        help="Age at the time of assessment.",
        group="History",
    ),
    Feature(
        name="diabetes", label="Diabetes", unit="", kind="binary",
        minimum=0, maximum=1, step=1, default=0,
        help="Diagnosed diabetes.",
        group="History",
    ),
    Feature(
        name="high_blood_pressure", label="High blood pressure", unit="", kind="binary",
        minimum=0, maximum=1, step=1, default=0,
        help="Diagnosed hypertension.",
        group="History",
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)

# An uploaded dataset needs at least this many rows to train or evaluate on.
MIN_DATASET_ROWS = 30


class ValidationError(ValueError):
    """`errors` maps field -> message."""

    def __init__(self, errors: dict[str, str]):
        self.errors = errors
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))


def parse_patient(data: Mapping[str, object]) -> dict[str, float]:
    """Validate one patient's inputs and return them as floats in model order."""
    errors: dict[str, str] = {}
    values: dict[str, float] = {}
    for feature in FEATURES:
        raw = data.get(feature.name)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            errors[feature.name] = "This field is required."
            continue
        try:
            value = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            errors[feature.name] = "Enter a number."
            continue
        if feature.kind == "binary" and value not in (0.0, 1.0):
            errors[feature.name] = "Choose yes or no."
            continue
        if not feature.minimum <= value <= feature.maximum:
            errors[feature.name] = _range_message(feature)
            continue
        values[feature.name] = value
    if errors:
        raise ValidationError(errors)
    return values


def _range_message(feature: Feature) -> str:
    """'Must be between 10 and 80 %.', leaving out the unit for unitless fields."""
    message = f"Must be between {feature.minimum:g} and {feature.maximum:g}"
    if feature.unit:
        message += f" {feature.unit}"
    return message + "."


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Return only the model features (and target) of an uploaded CSV, as numbers."""
    needed = list(FEATURE_NAMES)
    if require_target:
        needed.append(TARGET)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValidationError({"file": f"Missing column(s): {', '.join(missing)}."})
    out = df[needed].apply(pd.to_numeric, errors="coerce")
    bad = out.columns[out.isna().any()].tolist()
    if bad:
        raise ValidationError({"file": f"Empty or non-numeric values in: {', '.join(bad)}."})
    if require_target:
        if not set(out[TARGET].unique()) <= {0, 1}:
            raise ValidationError({"file": f"{TARGET} must contain only 0 and 1."})
        if out[TARGET].nunique() < 2:
            raise ValidationError({"file": f"{TARGET} must contain both outcomes (0 and 1)."})
    if len(out) < MIN_DATASET_ROWS:
        raise ValidationError({"file": f"Upload at least {MIN_DATASET_ROWS} rows."})
    return out
