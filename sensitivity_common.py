from __future__ import annotations

from dataclasses import asdict, fields
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable
import json
import os
import platform
import re
import sys

import numpy as np
import pandas as pd

STANDARD_KPIS = [
    "total_energy_MWh",
    "thermal_hvac_MWh",
    "fan_MWh",
    "pump_MWh",
    "auxiliary_MWh",
    "total_cost_USD",
    "co2_tonne",
    "mean_COP",
    "mean_residual_delta",
    "mean_comfort_dev_C",
    "occupied_discomfort_days",
    "filter_replacements",
    "hx_cleanings",
]

KPI_LABELS = {
    "total_energy_MWh": "Total HVAC-system energy (MWh)",
    "thermal_hvac_MWh": "Thermal HVAC electricity (MWh)",
    "fan_MWh": "Fan energy (MWh)",
    "pump_MWh": "Pump energy (MWh)",
    "auxiliary_MWh": "Auxiliary energy (MWh)",
    "total_cost_USD": "Total operating cost (USD)",
    "co2_tonne": "Operational emissions (tCO₂)",
    "mean_COP": "Mean effective COP",
    "mean_residual_delta": "Mean residual degradation index",
    "mean_comfort_dev_C": "Mean comfort deviation (°C)",
    "occupied_discomfort_days": "Occupied discomfort days",
    "filter_replacements": "Filter replacements",
    "hx_cleanings": "Heat-exchanger cleanings",
}

LOWER_IS_BETTER = {k: True for k in STANDARD_KPIS}
LOWER_IS_BETTER["mean_COP"] = False


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slug(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    value = re.sub(r"_+", "_", value).strip("_.")
    return value[:100] or "study"


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def json_hash(data: Any) -> str:
    return sha256(canonical_json(data).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: str | Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False, default=str))


def dataclass_from_dict(cls, values: dict[str, Any]):
    allowed = {f.name for f in fields(cls)}
    clean = {k: v for k, v in values.items() if k in allowed}
    return cls(**clean)


def standardize_summary(summary: dict[str, Any]) -> dict[str, float]:
    mapping = {
        "total_energy_MWh": "Total Energy MWh",
        "thermal_hvac_MWh": "Total Thermal HVAC Energy MWh",
        "fan_MWh": "Total Fan Energy MWh",
        "pump_MWh": "Total Pump Energy MWh",
        "auxiliary_MWh": "Total Auxiliary Energy MWh",
        "total_cost_USD": "Total Cost USD",
        "co2_tonne": "Total CO2 tonne",
        "mean_COP": "Mean COP",
        "mean_residual_delta": "Mean Degradation Index",
        "mean_comfort_dev_C": "Mean Comfort Deviation C",
        "occupied_discomfort_days": "Occupied Discomfort Days",
        "filter_replacements": "Filter Replacements count",
        "hx_cleanings": "HX Cleanings count",
    }
    out: dict[str, float] = {}
    for new, old in mapping.items():
        try:
            value = float(summary.get(old, np.nan))
        except Exception:
            value = np.nan
        out[new] = value
    return out


def finite_scalar_dict(values: dict[str, Any], required: Iterable[str] = STANDARD_KPIS) -> bool:
    for key in required:
        try:
            if not np.isfinite(float(values[key])):
                return False
        except Exception:
            return False
    return True


def software_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    for module_name in ["numpy", "pandas", "scipy", "matplotlib", "sklearn", "streamlit", "openpyxl"]:
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            versions[module_name] = f"not available: {exc}"
    return versions


def dataframe_records_hash(df: pd.DataFrame | None) -> str | None:
    if df is None:
        return None
    try:
        return sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
    except Exception:
        return json_hash(df.to_dict(orient="records"))
