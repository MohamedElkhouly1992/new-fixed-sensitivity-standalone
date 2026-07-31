from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import math

import numpy as np
from scipy.stats import norm, qmc

from sensitivity_common import canonical_json, json_hash


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    label: str
    target: str
    lower: float
    baseline: float
    upper: float
    distribution: str = "uniform"
    integer: bool = False
    enabled: bool = True
    group: str = "General"
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParameterSpec":
        spec = cls(
            name=str(data["name"]), label=str(data.get("label", data["name"])),
            target=str(data.get("target", "config")), lower=float(data["lower"]),
            baseline=float(data["baseline"]), upper=float(data["upper"]),
            distribution=str(data.get("distribution", "uniform")).lower(),
            integer=bool(data.get("integer", False)), enabled=bool(data.get("enabled", True)),
            group=str(data.get("group", "General")), description=str(data.get("description", "")),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.target not in {"building", "config"}:
            raise ValueError(f"Invalid target for {self.name}: {self.target}")
        if not self.lower < self.upper:
            raise ValueError(f"Lower bound must be smaller than upper bound for {self.name}")
        if not self.lower <= self.baseline <= self.upper:
            raise ValueError(f"Baseline must lie inside bounds for {self.name}")
        if self.distribution not in {"uniform", "triangular", "normal", "loguniform"}:
            raise ValueError(f"Unsupported distribution for {self.name}: {self.distribution}")
        if self.distribution == "loguniform" and self.lower <= 0:
            raise ValueError(f"Loguniform lower bound must be positive for {self.name}")

    def from_unit(self, value: float) -> float:
        u = float(np.clip(value, 0.0, 1.0))
        if self.distribution == "uniform":
            x = self.lower + u * (self.upper - self.lower)
        elif self.distribution == "triangular":
            mode = float(np.clip(self.baseline, self.lower, self.upper))
            c = (mode - self.lower) / (self.upper - self.lower)
            if u < c:
                x = self.lower + math.sqrt(u * (self.upper - self.lower) * (mode - self.lower))
            else:
                x = self.upper - math.sqrt((1.0 - u) * (self.upper - self.lower) * (self.upper - mode))
        elif self.distribution == "normal":
            # Baseline-centered normal, clipped by construction at approximately ±3σ.
            sigma = max((self.upper - self.lower) / 6.0, 1e-12)
            p_lo = norm.cdf((self.lower - self.baseline) / sigma)
            p_hi = norm.cdf((self.upper - self.baseline) / sigma)
            x = self.baseline + sigma * norm.ppf(p_lo + u * (p_hi - p_lo))
        else:
            x = math.exp(math.log(self.lower) + u * (math.log(self.upper) - math.log(self.lower)))
        if self.integer:
            x = int(round(x))
        return float(np.clip(x, self.lower, self.upper))


def enabled_specs(config: dict[str, Any]) -> list[ParameterSpec]:
    specs = [ParameterSpec.from_dict(row) for row in config.get("parameters", [])]
    specs = [s for s in specs if s.enabled]
    if not specs:
        raise ValueError("At least one sensitivity parameter must be enabled.")
    names = [s.name for s in specs]
    if len(names) != len(set(names)):
        raise ValueError("Sensitivity parameter names must be unique.")
    return specs


def baseline_parameters(specs: list[ParameterSpec]) -> dict[str, float]:
    return {s.name: float(int(round(s.baseline)) if s.integer else s.baseline) for s in specs}


def unit_to_parameters(specs: list[ParameterSpec], row: np.ndarray) -> dict[str, float]:
    return {s.name: s.from_unit(float(row[i])) for i, s in enumerate(specs)}


def _evaluation(
    *, method: str, sample_key: str, parameters: dict[str, float], strategy: str,
    severity: str, climate: str, seed: int, mode: str, meta: dict[str, Any],
    model_signature: str,
) -> dict[str, Any]:
    cache_payload = {
        "model_signature": model_signature,
        "parameters": parameters,
        "strategy": strategy,
        "severity": severity,
        "climate": climate,
        "seed": int(seed),
        "mode": mode,
    }
    return {
        "method": method,
        "sample_key": sample_key,
        "parameters": parameters,
        "strategy": strategy,
        "severity": severity,
        "climate": climate,
        "seed": int(seed),
        "mode": mode,
        "meta": meta,
        "cache_key": json_hash(cache_payload),
    }


def build_plan(config: dict[str, Any], model_signature: str) -> list[dict[str, Any]]:
    specs = enabled_specs(config)
    analysis = config["analysis"]
    scenario = config["scenario"]
    strategy = scenario.get("primary_strategy", "S3")
    severity = scenario.get("severity", "Moderate")
    climate = scenario.get("climate", "C0_Baseline")
    seed0 = int(scenario.get("seed", 42))
    base = baseline_parameters(specs)
    plan: list[dict[str, Any]] = []

    def add(**kwargs):
        plan.append(_evaluation(model_signature=model_signature, **kwargs))

    if analysis.get("connectivity", {}).get("enabled", True):
        method = "connectivity"
        frac = float(analysis["connectivity"].get("perturbation_fraction", 0.50))
        add(method=method, sample_key="baseline", parameters=base, strategy=strategy, severity=severity, climate=climate, seed=seed0, mode="standard", meta={"role": "baseline"})
        for i, spec in enumerate(specs):
            value = min(spec.upper, max(spec.lower, spec.baseline * (1.0 + frac)))
            if abs(value - spec.baseline) < 1e-15:
                value = spec.upper
            params = dict(base); params[spec.name] = float(int(round(value)) if spec.integer else value)
            add(method=method, sample_key=f"{i:03d}_{spec.name}", parameters=params, strategy=strategy, severity=severity, climate=climate, seed=seed0, mode="standard", meta={"role": "perturbed", "parameter": spec.name, "baseline": spec.baseline, "value": params[spec.name]})

    if analysis.get("oat", {}).get("enabled", True):
        method = "oat"
        add(method=method, sample_key="baseline", parameters=base, strategy=strategy, severity=severity, climate=climate, seed=seed0, mode="standard", meta={"role": "baseline"})
        for i, spec in enumerate(specs):
            for side, value in [("low", spec.lower), ("high", spec.upper)]:
                params = dict(base); params[spec.name] = float(int(round(value)) if spec.integer else value)
                add(method=method, sample_key=f"{i:03d}_{spec.name}_{side}", parameters=params, strategy=strategy, severity=severity, climate=climate, seed=seed0, mode="standard", meta={"role": side, "parameter": spec.name, "value": params[spec.name], "baseline": spec.baseline})

    if analysis.get("morris", {}).get("enabled", True):
        settings = analysis["morris"]
        method = "morris"
        trajectories = int(settings.get("trajectories", 10))
        levels = int(settings.get("levels", 6))
        if levels < 4 or levels % 2:
            raise ValueError("Morris levels must be an even integer >= 4.")
        delta = levels / (2.0 * (levels - 1.0))
        rng = np.random.default_rng(int(settings.get("seed", seed0 + 1000)))
        grid = np.linspace(0.0, 1.0, levels)
        for t in range(trajectories):
            x = rng.choice(grid[grid <= 1.0 - delta + 1e-12], size=len(specs), replace=True).astype(float)
            perm = rng.permutation(len(specs))
            add(method=method, sample_key=f"t{t:04d}_p000", parameters=unit_to_parameters(specs, x), strategy=strategy, severity=severity, climate=climate, seed=seed0 + t, mode="standard", meta={"trajectory": t, "point_index": 0, "changed_parameter": None, "delta_unit": delta})
            for step, j in enumerate(perm, start=1):
                direction = 1.0 if x[j] <= 1.0 - delta + 1e-12 else -1.0
                x = x.copy(); x[j] = float(np.clip(x[j] + direction * delta, 0.0, 1.0))
                add(method=method, sample_key=f"t{t:04d}_p{step:03d}", parameters=unit_to_parameters(specs, x), strategy=strategy, severity=severity, climate=climate, seed=seed0 + t, mode="standard", meta={"trajectory": t, "point_index": step, "changed_parameter": specs[j].name, "direction": direction, "delta_unit": delta})

    if analysis.get("sobol", {}).get("enabled", True):
        settings = analysis["sobol"]
        method = "sobol"
        n = int(settings.get("base_n", 64))
        sobol_seed = int(settings.get("seed", seed0 + 2000))
        sampler = qmc.Sobol(d=2 * len(specs), scramble=True, seed=sobol_seed)
        unit = sampler.random(n)
        a = unit[:, :len(specs)]
        b = unit[:, len(specs):]
        for r in range(n):
            add(method=method, sample_key=f"A_{r:06d}", parameters=unit_to_parameters(specs, a[r]), strategy=strategy, severity=severity, climate=climate, seed=seed0, mode="standard", meta={"role": "A", "base_index": r})
            add(method=method, sample_key=f"B_{r:06d}", parameters=unit_to_parameters(specs, b[r]), strategy=strategy, severity=severity, climate=climate, seed=seed0, mode="standard", meta={"role": "B", "base_index": r})
            for j, spec in enumerate(specs):
                ab = a[r].copy(); ab[j] = b[r, j]
                add(method=method, sample_key=f"AB_{j:03d}_{r:06d}", parameters=unit_to_parameters(specs, ab), strategy=strategy, severity=severity, climate=climate, seed=seed0, mode="standard", meta={"role": "AB", "base_index": r, "parameter": spec.name, "parameter_index": j})

    if analysis.get("monte_carlo", {}).get("enabled", True):
        settings = analysis["monte_carlo"]
        method = "monte_carlo"
        n = int(settings.get("samples", 100))
        sampler_name = str(settings.get("sampler", "latin_hypercube")).lower()
        mc_seed = int(settings.get("seed", seed0 + 3000))
        if sampler_name in {"latin_hypercube", "lhs"}:
            unit = qmc.LatinHypercube(d=len(specs), seed=mc_seed).random(n)
        elif sampler_name == "sobol":
            unit = qmc.Sobol(d=len(specs), scramble=True, seed=mc_seed).random(n)
        else:
            unit = np.random.default_rng(mc_seed).random((n, len(specs)))
        strategies = list(settings.get("strategies", ["S0", "S1", "S2", "S3"]))
        for r in range(n):
            params = unit_to_parameters(specs, unit[r])
            for s_idx, stg in enumerate(strategies):
                add(method=method, sample_key=f"sample_{r:06d}_{stg}", parameters=params, strategy=stg, severity=severity, climate=climate, seed=seed0 + r, mode="standard", meta={"sample_index": r, "strategy_index": s_idx, "sampler": sampler_name})

    if analysis.get("ablation", {}).get("enabled", True):
        method = "ablation"
        modes = ["standard", "no_degradation", "control_only", "maintenance_only", "without_degradation_feedback"]
        for idx, mode in enumerate(modes):
            add(method=method, sample_key=f"{idx:02d}_{mode}", parameters=base, strategy="S3", severity=severity, climate=climate, seed=seed0, mode=mode, meta={"ablation_mode": mode})

    if analysis.get("optimizer_robustness", {}).get("enabled", True):
        settings = analysis["optimizer_robustness"]
        method = "optimizer_robustness"
        populations = [int(v) for v in settings.get("populations", [8, 18, 30])]
        iterations = [int(v) for v in settings.get("iterations", [4, 10, 20])]
        seeds = [int(v) for v in settings.get("seeds", [11, 22, 33, 44, 55])]
        for pop in populations:
            for iters in iterations:
                for seed in seeds:
                    params = dict(base); params["APO_POP"] = float(pop); params["APO_ITERS"] = float(iters)
                    add(method=method, sample_key=f"p{pop:03d}_i{iters:03d}_s{seed:06d}", parameters=params, strategy="S3", severity=severity, climate=climate, seed=seed, mode="standard", meta={"APO_POP": pop, "APO_ITERS": iters, "optimizer_seed": seed})

    if analysis.get("benchmarks", {}).get("enabled", True):
        method = "benchmarks"
        cases = analysis["benchmarks"].get("cases", [
            {"name": "S0_clean_reference", "strategy": "S0", "severity": "Mild", "climate": "C0_Baseline", "mode": "no_degradation"},
            {"name": "S0_moderate", "strategy": "S0", "severity": "Moderate", "climate": "C0_Baseline", "mode": "standard"},
            {"name": "S3_moderate", "strategy": "S3", "severity": "Moderate", "climate": "C0_Baseline", "mode": "standard"},
            {"name": "S0_high_future", "strategy": "S0", "severity": "High", "climate": "C3_FutureHot", "mode": "standard"},
            {"name": "S3_high_future", "strategy": "S3", "severity": "High", "climate": "C3_FutureHot", "mode": "standard"},
        ])
        for idx, case in enumerate(cases):
            add(method=method, sample_key=f"{idx:03d}_{case['name']}", parameters=base, strategy=case.get("strategy", strategy), severity=case.get("severity", severity), climate=case.get("climate", climate), seed=int(case.get("seed", seed0)), mode=case.get("mode", "standard"), meta={"case_name": case["name"]})

    if not plan:
        raise ValueError("No analyses are enabled in the configuration.")
    return plan
