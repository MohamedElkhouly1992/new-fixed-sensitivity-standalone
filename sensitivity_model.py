from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any
import gc
import json

import pandas as pd

from hvac_v3_engine import (
    BuildingSpec,
    HVACConfig,
    _load_base_weather,
    aggregate_zone_occupancy,
    simulate_combo,
)

from sensitivity_common import dataclass_from_dict, dataframe_records_hash, finite_scalar_dict, json_hash, standardize_summary


class OfficialHVACModel:
    """Thin adapter that delegates every physical calculation to hvac_v3_engine.py."""

    def __init__(self, config: dict[str, Any], package_root: str | Path):
        self.config = config
        self.package_root = Path(package_root)
        self.base_building = dataclass_from_dict(BuildingSpec, config.get("building", {}))
        self.base_hvac = dataclass_from_dict(HVACConfig, config.get("hvac_config", {}))
        sim = config.get("simulation", {})
        self.base_hvac.years = int(sim.get("analysis_years", self.base_hvac.years))
        self.base_hvac.TIME_STEP_HOURS = float(sim.get("time_step_hours", self.base_hvac.TIME_STEP_HOURS))
        self.degradation_model = str(sim.get("degradation_model", self.base_hvac.degradation_model))
        self.random_state = int(config.get("scenario", {}).get("seed", 42))

        zone_path = sim.get("zone_table_csv")
        schedule_path = sim.get("operation_schedule_csv")
        self.zone_df = self._read_optional_csv(zone_path)
        self.operation_schedule_df = self._read_optional_csv(schedule_path)

        weather = config.get("weather", {})
        mode = str(weather.get("mode", "synthetic"))
        epw_path = self._resolve_optional_path(weather.get("epw_path"))
        csv_path = self._resolve_optional_path(weather.get("csv_path"))
        self.base_weather, self.weather_meta = _load_base_weather(
            weather_mode=mode,
            epw_path=str(epw_path) if epw_path else None,
            csv_path=str(csv_path) if csv_path else None,
            weather_df=None,
            random_state=self.random_state,
            time_step_hours=self.base_hvac.TIME_STEP_HOURS,
        )
        signature = {
            "building": asdict(self.base_building),
            "hvac_config": asdict(self.base_hvac),
            "simulation": sim,
            "weather": weather,
            "weather_meta": self.weather_meta,
            "weather_hash": dataframe_records_hash(self.base_weather),
            "zone_hash": dataframe_records_hash(self.zone_df),
            "schedule_hash": dataframe_records_hash(self.operation_schedule_df),
        }
        self.model_signature = json_hash(signature)

    def _resolve_optional_path(self, value: Any) -> Path | None:
        if not value:
            return None
        p = Path(str(value))
        return p if p.is_absolute() else self.package_root / p

    def _read_optional_csv(self, value: Any) -> pd.DataFrame | None:
        path = self._resolve_optional_path(value)
        if path is None:
            return None
        if not path.exists():
            raise FileNotFoundError(f"Configured CSV not found: {path}")
        return pd.read_csv(path)

    def evaluate(self, row: dict[str, Any]) -> dict[str, Any]:
        bldg = BuildingSpec(**asdict(self.base_building))
        cfg = HVACConfig(**asdict(self.base_hvac))
        parameters = json.loads(row["parameters_json"]) if isinstance(row.get("parameters_json"), str) else dict(row.get("parameters", {}))
        for name, raw in parameters.items():
            value: Any = float(raw)
            if hasattr(bldg, name):
                setattr(bldg, name, value)
            elif hasattr(cfg, name):
                if name in {"FILTER_INTERVAL", "HX_INTERVAL", "APO_POP", "APO_ITERS"}:
                    value = int(round(value))
                setattr(cfg, name, value)
                if name in {"COP_COOL_NOM", "COP_HEAT_NOM", "FAN_EFF", "PUMP_SPECIFIC_W_M2", "AUXILIARY_W_M2"}:
                    cfg.USE_HVAC_PRESET = False
                    cfg.hvac_system_type = "Custom"
            else:
                raise AttributeError(f"Parameter {name!r} is absent from BuildingSpec and HVACConfig.")

        mode = str(row.get("mode", "standard"))
        if mode == "no_degradation":
            cfg.USE_DEGRADATION = False
            cfg.USE_MAINTENANCE_COST = False
        elif mode == "control_only":
            cfg.DEG_TRIGGER = 10.0
            cfg.RF_WARN = 1e9
            cfg.DP_WARN = 1e9
        elif mode == "maintenance_only":
            cfg.T_SP_MIN = cfg.T_SET
            cfg.T_SP_MAX = cfg.T_SET
            cfg.AF_MIN = 1.0
            cfg.AF_MAX = 1.0
        elif mode == "without_degradation_feedback":
            remainder = max(cfg.W_ENERGY + cfg.W_COMFORT + cfg.W_CARBON, 1e-12)
            cfg.W_ENERGY /= remainder
            cfg.W_COMFORT /= remainder
            cfg.W_CARBON /= remainder
            cfg.W_DEGRAD = 0.0
        elif mode != "standard":
            raise ValueError(f"Unsupported evaluation mode: {mode}")

        bldg, zone_meta = aggregate_zone_occupancy(bldg, self.zone_df)
        _, _, summary = simulate_combo(
            strategy=str(row["strategy"]),
            severity=str(row["severity"]),
            climate_name=str(row["climate"]),
            bldg=bldg,
            base_cfg=cfg,
            base_weather=self.base_weather,
            schedule_profile=zone_meta.get("schedule_profile"),
            random_state=int(row["seed"]),
            degradation_model=self.degradation_model,
            operation_schedule_df=self.operation_schedule_df,
            summary_only=True,
        )
        output = standardize_summary(summary)
        output.update({
            "strategy": str(row["strategy"]),
            "severity": str(row["severity"]),
            "climate": str(row["climate"]),
            "mode": mode,
        })
        if not finite_scalar_dict(output):
            raise ArithmeticError(f"Solver returned a non-finite required KPI: {output}")
        del summary
        gc.collect()
        return output
