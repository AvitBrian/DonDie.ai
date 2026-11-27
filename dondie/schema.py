"""Input schema for DonDie: the clinical features the model uses, their units,
accepted ranges, and validation helpers shared by the web form, the JSON API,
and the evaluate/retrain uploads."""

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
        return "low" if value < low else "high" if value > high else None


FEATURES: tuple[Feature, ...] = (
    Feature("ejection_fraction", "Ejection fraction", "%", "number", 10, 80, 1, 38,
            "Share of blood the left ventricle pumps out with each beat.",
            group="Heart", typical=(50, 70)),
    Feature("serum_creatinine", "Serum creatinine", "mg/dL", "number", 0.3, 10, 0.1, 1.1,
            "Kidney function marker.", group="Bloodwork", typical=(0.6, 1.3)),
    Feature("creatinine_phosphokinase", "Creatinine phosphokinase (CPK)", "mcg/L", "number", 10, 10000, 1, 250,
            "Enzyme released when muscle, including heart muscle, is damaged.",
            group="Bloodwork", typical=(10, 120)),
    Feature("platelets", "Platelets", "per mL", "number", 25000, 900000, 1000, 263000,
            "Platelet count.", group="Bloodwork", typical=(150000, 450000)),
    Feature("age", "Age", "years", "number", 18, 110, 1, 60,
            "Age at the time of assessment.", group="History"),
    Feature("diabetes", "Diabetes", "", "binary", 0, 1, 1, 0,
            "Diagnosed diabetes.", group="History"),
    Feature("high_blood_pressure", "High blood pressure", "", "binary", 0, 1, 1, 0,
            "Diagnosed hypertension.", group="History"),
)

GROUPS: tuple[str, ...] = ("Heart", "Bloodwork", "History")

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
_BY_NAME = {f.name: f for f in FEATURES}


class ValidationError(ValueError):
    """Raised when input does not match the schema. `errors` maps field -> message."""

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
            errors[feature.name] = (
                f"Must be between {feature.minimum:g} and {feature.maximum:g}"
                + (f" {feature.unit}" if feature.unit else "") + "."
            )
            continue
        values[feature.name] = value
    if errors:
        raise ValidationError(errors)
    return values


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Check an uploaded CSV has the needed columns and clean numeric values.

    Returns a frame with only the model features (and the target, if required).
    """
    needed = list(FEATURE_NAMES) + ([TARGET] if require_target else [])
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
    if len(out) < 30:
        raise ValidationError({"file": "Upload at least 30 rows."})
    return out


def feature(name: str) -> Feature:
    return _BY_NAME[name]
