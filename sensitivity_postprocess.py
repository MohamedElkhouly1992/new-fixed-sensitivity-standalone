from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json
import math
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sensitivity_common import KPI_LABELS, LOWER_IS_BETTER, STANDARD_KPIS, atomic_write_json, software_versions, utc_now
from sensitivity_design import enabled_specs
from sensitivity_store import StudyStore


def _expanded_dataframe(store: StudyStore) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in store.evaluations():
        record = {k: row[k] for k in ["id", "method", "sample_key", "strategy", "severity", "climate", "seed", "mode", "status", "attempts", "started_at", "completed_at", "error"]}
        params = json.loads(row["parameters_json"])
        meta = json.loads(row["meta_json"])
        output = json.loads(row["output_json"]) if row.get("output_json") else {}
        record.update({f"param__{k}": v for k, v in params.items()})
        record.update({f"meta__{k}": v for k, v in meta.items()})
        record.update(output)
        rows.append(record)
    return pd.DataFrame(rows)


def _save_figure(fig: plt.Figure, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(base_path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _barh(df: pd.DataFrame, label: str, value: str, title: str, xlabel: str, path: Path, top: int = 20) -> None:
    data = df.copy().replace([np.inf, -np.inf], np.nan).dropna(subset=[value]).sort_values(value).tail(top)
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.38 * len(data) + 1.8)))
    ax.barh(data[label].astype(str), data[value].astype(float))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.25)
    _save_figure(fig, path)


def _oat(df: pd.DataFrame, out: Path, figure_kpis: list[str] | None = None) -> list[Path]:
    data = df[(df.method == "oat") & (df.status == "completed")].copy()
    if data.empty:
        return []
    baseline = data[data["meta__role"] == "baseline"].iloc[0]
    rows = []
    for param in sorted(data["meta__parameter"].dropna().unique()):
        p = data[data["meta__parameter"] == param]
        low = p[p["meta__role"] == "low"].iloc[0]
        high = p[p["meta__role"] == "high"].iloc[0]
        x0 = float(low["meta__baseline"]); xl = float(low["meta__value"]); xh = float(high["meta__value"])
        for kpi in STANDARD_KPIS:
            y0, yl, yh = float(baseline[kpi]), float(low[kpi]), float(high[kpi])
            low_pct = (yl - y0) / abs(y0) * 100.0 if abs(y0) > 1e-12 else np.nan
            high_pct = (yh - y0) / abs(y0) * 100.0 if abs(y0) > 1e-12 else np.nan
            x_span = (xh - xl) / abs(x0) if abs(x0) > 1e-12 else np.nan
            elasticity = ((yh - yl) / abs(y0)) / x_span if abs(y0) > 1e-12 and np.isfinite(x_span) and abs(x_span) > 1e-12 else np.nan
            rows.append({"parameter": param, "kpi": kpi, "baseline_input": x0, "low_input": xl, "high_input": xh, "baseline_output": y0, "low_output": yl, "high_output": yh, "low_change_pct": low_pct, "high_change_pct": high_pct, "central_elasticity": elasticity, "max_abs_change_pct": np.nanmax(np.abs([low_pct, high_pct]))})
    result = pd.DataFrame(rows)
    path = out / "oat_sensitivity_all_kpis.csv"; result.to_csv(path, index=False)
    paths = [path]
    fig_dir = out / "figures"
    for kpi in (figure_kpis or STANDARD_KPIS):
        sub = result[result.kpi == kpi].sort_values("max_abs_change_pct", ascending=False).head(20).sort_values("max_abs_change_pct")
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, max(5, 0.42 * len(sub) + 2)))
        y = np.arange(len(sub))
        ax.barh(y - 0.18, sub.low_change_pct, height=0.35, label="Lower bound")
        ax.barh(y + 0.18, sub.high_change_pct, height=0.35, label="Upper bound")
        ax.axvline(0, linewidth=0.8)
        ax.set_yticks(y, sub.parameter)
        ax.set_xlabel("Signed KPI change relative to baseline (%)")
        ax.set_title(f"OAT sensitivity — {KPI_LABELS[kpi]}")
        ax.legend(frameon=False)
        ax.grid(axis="x", alpha=0.25)
        _save_figure(fig, fig_dir / f"oat_{kpi}")
    return paths


def _connectivity(df: pd.DataFrame, out: Path) -> list[Path]:
    data = df[(df.method == "connectivity") & (df.status == "completed")].copy()
    if data.empty:
        return []
    baseline = data[data["meta__role"] == "baseline"].iloc[0]
    rows = []
    for _, r in data[data["meta__role"] == "perturbed"].iterrows():
        changes = {}
        for kpi in STANDARD_KPIS:
            y0, y1 = float(baseline[kpi]), float(r[kpi])
            changes[kpi] = (y1 - y0) / max(abs(y0), 1e-12) * 100.0
        rows.append({"parameter": r["meta__parameter"], "baseline_input": r["meta__baseline"], "perturbed_input": r["meta__value"], **{f"change_pct__{k}": v for k, v in changes.items()}, "max_abs_kpi_change_pct": max(abs(v) for v in changes.values()), "connected": max(abs(v) for v in changes.values()) > 1e-8})
    result = pd.DataFrame(rows).sort_values("max_abs_kpi_change_pct", ascending=False)
    path = out / "parameter_connectivity.csv"; result.to_csv(path, index=False)
    _barh(result, "parameter", "max_abs_kpi_change_pct", "Parameter connectivity diagnostic", "Maximum absolute KPI change (%)", out / "figures/connectivity")
    return [path]


def _morris(df: pd.DataFrame, out: Path, figure_kpis: list[str] | None = None) -> list[Path]:
    data = df[(df.method == "morris") & (df.status == "completed")].copy()
    if data.empty:
        return []
    effects = []
    for trajectory, grp in data.groupby("meta__trajectory"):
        grp = grp.sort_values("meta__point_index")
        previous = None
        for _, row in grp.iterrows():
            if previous is not None:
                parameter = row["meta__changed_parameter"]
                delta = float(row["meta__delta_unit"]) * float(row.get("meta__direction", 1.0))
                for kpi in STANDARD_KPIS:
                    raw = (float(row[kpi]) - float(previous[kpi])) / delta
                    normalized = ((float(row[kpi]) - float(previous[kpi])) / max(abs(float(previous[kpi])), 1e-12)) / delta
                    effects.append({"trajectory": trajectory, "parameter": parameter, "kpi": kpi, "elementary_effect": raw, "normalized_elementary_effect": normalized})
            previous = row
    ee = pd.DataFrame(effects)
    ee_path = out / "morris_elementary_effects.csv"; ee.to_csv(ee_path, index=False)
    summary = ee.groupby(["parameter", "kpi"], as_index=False).agg(mu=("normalized_elementary_effect", "mean"), mu_star=("normalized_elementary_effect", lambda s: float(np.mean(np.abs(s)))), sigma=("normalized_elementary_effect", "std"), n_effects=("normalized_elementary_effect", "count"))
    summary["rank_mu_star"] = summary.groupby("kpi")["mu_star"].rank(ascending=False, method="dense")
    path = out / "morris_indices.csv"; summary.to_csv(path, index=False)
    for kpi in (figure_kpis or STANDARD_KPIS):
        sub = summary[summary.kpi == kpi].copy().dropna(subset=["mu_star", "sigma"])
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(sub.mu_star, sub.sigma)
        for _, r in sub.iterrows():
            ax.annotate(str(r.parameter), (r.mu_star, r.sigma), fontsize=8, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel("μ* (mean absolute normalized elementary effect)")
        ax.set_ylabel("σ (interaction/nonlinearity indicator)")
        ax.set_title(f"Morris screening — {KPI_LABELS[kpi]}")
        ax.grid(alpha=0.25)
        _save_figure(fig, out / f"figures/morris_{kpi}")
    return [ee_path, path]


def _safe_quantile(values: list[float], q: float) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.quantile(arr, q)) if arr.size else np.nan

def _sobol_indices(ya: np.ndarray, yb: np.ndarray, yab: np.ndarray) -> tuple[float, float]:
    variance = float(np.var(np.concatenate([ya, yb]), ddof=1))
    if not np.isfinite(variance) or variance <= 1e-18:
        return np.nan, np.nan
    s1 = float(np.mean(yb * (yab - ya)) / variance)
    st = float(0.5 * np.mean((ya - yab) ** 2) / variance)
    return s1, st


def _sobol(df: pd.DataFrame, out: Path, config: dict[str, Any], figure_kpis: list[str] | None = None) -> list[Path]:
    data = df[(df.method == "sobol") & (df.status == "completed")].copy()
    if data.empty:
        return []
    n = int(data["meta__base_index"].max()) + 1
    parameters = sorted(data.loc[data["meta__role"] == "AB", "meta__parameter"].dropna().unique())
    bootstrap = int(config["analysis"]["sobol"].get("bootstrap_repetitions", 200))
    ci = float(config["analysis"]["sobol"].get("confidence_level", 0.95))
    rng = np.random.default_rng(int(config["analysis"]["sobol"].get("bootstrap_seed", 99173)))
    rows = []
    convergence_rows = []
    convergence_n = sorted(set(int(x) for x in config["analysis"]["sobol"].get("convergence_n", [n]) if int(x) <= n and int(x) >= 4))
    if n not in convergence_n:
        convergence_n.append(n)
    for kpi in STANDARD_KPIS:
        a = data[data["meta__role"] == "A"].sort_values("meta__base_index")[kpi].to_numpy(float)
        b = data[data["meta__role"] == "B"].sort_values("meta__base_index")[kpi].to_numpy(float)
        for param in parameters:
            ab = data[(data["meta__role"] == "AB") & (data["meta__parameter"] == param)].sort_values("meta__base_index")[kpi].to_numpy(float)
            s1, st = _sobol_indices(a, b, ab)
            boot_s1, boot_st = [], []
            for _ in range(bootstrap):
                idx = rng.integers(0, n, size=n)
                bs1, bst = _sobol_indices(a[idx], b[idx], ab[idx])
                boot_s1.append(bs1); boot_st.append(bst)
            alpha = (1.0 - ci) / 2.0
            rows.append({"parameter": param, "kpi": kpi, "S1": s1, "ST": st, "interaction_gap": st - s1, "S1_ci_low": _safe_quantile(boot_s1, alpha), "S1_ci_high": _safe_quantile(boot_s1, 1-alpha), "ST_ci_low": _safe_quantile(boot_st, alpha), "ST_ci_high": _safe_quantile(boot_st, 1-alpha), "base_N": n, "bootstrap_repetitions": bootstrap})
            for n_sub in convergence_n:
                cs1, cst = _sobol_indices(a[:n_sub], b[:n_sub], ab[:n_sub])
                convergence_rows.append({"parameter": param, "kpi": kpi, "N": n_sub, "S1": cs1, "ST": cst})
    result = pd.DataFrame(rows)
    path = out / "sobol_indices.csv"; result.to_csv(path, index=False)
    conv = pd.DataFrame(convergence_rows); conv_path = out / "sobol_convergence.csv"; conv.to_csv(conv_path, index=False)
    for kpi in (figure_kpis or STANDARD_KPIS):
        sub = result[result.kpi == kpi].sort_values("ST", ascending=False).head(20).sort_values("ST")
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, max(5, 0.4 * len(sub) + 2)))
        y = np.arange(len(sub))
        ax.barh(y - 0.18, sub.S1, height=0.35, label="First-order S1")
        ax.barh(y + 0.18, sub.ST, height=0.35, label="Total-order ST")
        ax.set_yticks(y, sub.parameter)
        ax.set_xlabel("Sobol sensitivity index")
        ax.set_title(f"Sobol indices — {KPI_LABELS[kpi]}")
        ax.legend(frameon=False)
        ax.grid(axis="x", alpha=0.25)
        _save_figure(fig, out / f"figures/sobol_{kpi}")
    return [path, conv_path]


def _monte_carlo(df: pd.DataFrame, out: Path) -> list[Path]:
    data = df[(df.method == "monte_carlo") & (df.status == "completed")].copy()
    if data.empty:
        return []
    summary_rows = []
    for strategy, grp in data.groupby("strategy"):
        for kpi in STANDARD_KPIS:
            values = grp[kpi].astype(float)
            summary_rows.append({"strategy": strategy, "kpi": kpi, "n": len(values), "mean": values.mean(), "std": values.std(ddof=1), "cv_pct": values.std(ddof=1) / abs(values.mean()) * 100.0 if abs(values.mean()) > 1e-12 else np.nan, "p05": values.quantile(0.05), "p50": values.quantile(0.50), "p95": values.quantile(0.95), "min": values.min(), "max": values.max()})
    summary = pd.DataFrame(summary_rows); summary_path = out / "monte_carlo_summary.csv"; summary.to_csv(summary_path, index=False)
    ranking_rows = []
    for kpi in STANDARD_KPIS:
        pivot = data.pivot(index="meta__sample_index", columns="strategy", values=kpi)
        winners = pivot.idxmin(axis=1) if LOWER_IS_BETTER[kpi] else pivot.idxmax(axis=1)
        probs = winners.value_counts(normalize=True)
        for strategy in pivot.columns:
            ranking_rows.append({"kpi": kpi, "strategy": strategy, "probability_best": float(probs.get(strategy, 0.0)), "n_samples": len(pivot)})
    ranking = pd.DataFrame(ranking_rows); ranking_path = out / "strategy_ranking_probabilities.csv"; ranking.to_csv(ranking_path, index=False)
    paired_rows = []
    for kpi in STANDARD_KPIS:
        pivot = data.pivot(index="meta__sample_index", columns="strategy", values=kpi)
        if {"S0", "S3"}.issubset(pivot.columns):
            raw = pivot["S3"] - pivot["S0"]
            beneficial = pivot["S0"] - pivot["S3"] if LOWER_IS_BETTER[kpi] else pivot["S3"] - pivot["S0"]
            for idx in pivot.index:
                paired_rows.append({"sample_index": idx, "kpi": kpi, "S0": pivot.loc[idx, "S0"], "S3": pivot.loc[idx, "S3"], "S3_minus_S0": raw.loc[idx], "beneficial_improvement": beneficial.loc[idx]})
    paired = pd.DataFrame(paired_rows); paired_path = out / "paired_S3_vs_S0.csv"; paired.to_csv(paired_path, index=False)
    for kpi in ["total_energy_MWh", "mean_COP", "mean_residual_delta", "mean_comfort_dev_C", "total_cost_USD", "co2_tonne"]:
        sub = data[["strategy", kpi]].dropna()
        if sub.empty:
            continue
        strategies = sorted(sub.strategy.unique())
        arrays = [sub[sub.strategy == s][kpi].to_numpy(float) for s in strategies]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.boxplot(arrays, labels=strategies, showfliers=False)
        ax.set_ylabel(KPI_LABELS[kpi])
        ax.set_title(f"Paired uncertainty propagation — {KPI_LABELS[kpi]}")
        ax.grid(axis="y", alpha=0.25)
        _save_figure(fig, out / f"figures/monte_carlo_{kpi}")
    return [summary_path, ranking_path, paired_path]


def _ablation(df: pd.DataFrame, out: Path) -> list[Path]:
    data = df[(df.method == "ablation") & (df.status == "completed")].copy()
    if data.empty:
        return []
    baseline = data[data["mode"] == "standard"].iloc[0]
    rows = []
    for _, r in data.iterrows():
        for kpi in STANDARD_KPIS:
            b = float(baseline[kpi]); value = float(r[kpi])
            rows.append({"mode": r["mode"], "kpi": kpi, "value": value, "standard_value": b, "delta": value-b, "delta_pct": (value-b)/abs(b)*100.0 if abs(b)>1e-12 else np.nan})
    result = pd.DataFrame(rows); path = out / "s3_ablation.csv"; result.to_csv(path, index=False)
    for kpi in ["total_energy_MWh", "mean_COP", "mean_residual_delta", "mean_comfort_dev_C", "total_cost_USD"]:
        sub = result[result.kpi == kpi]
        if sub.empty: continue
        fig, ax = plt.subplots(figsize=(9,5))
        ax.bar(sub["mode"], sub["value"])
        ax.set_ylabel(KPI_LABELS[kpi]); ax.set_title(f"S3 ablation — {KPI_LABELS[kpi]}")
        ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=0.25)
        _save_figure(fig, out / f"figures/ablation_{kpi}")
    return [path]


def _optimizer(df: pd.DataFrame, out: Path) -> list[Path]:
    data = df[(df.method == "optimizer_robustness") & (df.status == "completed")].copy()
    if data.empty:
        return []
    rows = []
    for (pop, iters), grp in data.groupby(["meta__APO_POP", "meta__APO_ITERS"]):
        for kpi in STANDARD_KPIS:
            values = grp[kpi].astype(float)
            rows.append({"APO_POP": pop, "APO_ITERS": iters, "kpi": kpi, "n_seeds": len(values), "mean": values.mean(), "std": values.std(ddof=1), "cv_pct": values.std(ddof=1)/abs(values.mean())*100.0 if abs(values.mean())>1e-12 else np.nan, "min": values.min(), "max": values.max()})
    summary = pd.DataFrame(rows); path = out / "optimizer_robustness_summary.csv"; summary.to_csv(path, index=False)
    raw_path = out / "optimizer_robustness_raw.csv"; data.to_csv(raw_path, index=False)
    energy = summary[summary.kpi == "total_energy_MWh"].copy()
    if not energy.empty:
        energy["setting"] = energy["APO_POP"].astype(int).astype(str) + "×" + energy["APO_ITERS"].astype(int).astype(str)
        _barh(energy, "setting", "cv_pct", "S3 optimizer seed robustness", "Energy coefficient of variation across seeds (%)", out / "figures/optimizer_energy_cv", top=50)
    return [path, raw_path]


def _benchmarks(df: pd.DataFrame, out: Path) -> list[Path]:
    data = df[(df.method == "benchmarks") & (df.status == "completed")].copy()
    if data.empty:
        return []
    cols = ["meta__case_name", "strategy", "severity", "climate", "mode", *STANDARD_KPIS]
    result = data[cols].rename(columns={"meta__case_name": "case_name"})
    path = out / "benchmark_cases.csv"; result.to_csv(path, index=False)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(result.case_name, result.total_energy_MWh)
    ax.set_ylabel(KPI_LABELS["total_energy_MWh"]); ax.set_title("Benchmark stress cases")
    ax.tick_params(axis="x", rotation=25); ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, out / "figures/benchmarks_energy")
    return [path]


def finalize_study(study_dir: str | Path, force: bool = False) -> dict[str, Any]:
    study_dir = Path(study_dir)
    store = StudyStore(study_dir)
    counts = store.counts()
    if not force and (counts["pending"] or counts["running"]):
        raise RuntimeError(f"Study is not complete: {counts}")
    config = json.loads((study_dir / "study_config.json").read_text(encoding="utf-8"))
    store.set_study_status("finalizing")
    out = study_dir / "results"; out.mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
    df = _expanded_dataframe(store)
    df.to_csv(out / "all_evaluations.csv", index=False)
    df[df.status == "failed"].to_csv(out / "failed_evaluations.csv", index=False)
    seed_cols = [c for c in ["id", "method", "sample_key", "strategy", "seed", "meta__sample_index", "meta__trajectory", "meta__optimizer_seed"] if c in df.columns]
    df[seed_cols].to_csv(out / "random_seed_registry.csv", index=False)

    produced: list[Path] = []
    figure_kpis = [k for k in config.get("reporting", {}).get("figure_kpis", ["total_energy_MWh", "mean_COP", "mean_residual_delta", "mean_comfort_dev_C", "total_cost_USD", "co2_tonne", "filter_replacements", "hx_cleanings"]) if k in STANDARD_KPIS]
    produced.extend(_connectivity(df, out))
    produced.extend(_oat(df, out, figure_kpis))
    produced.extend(_morris(df, out, figure_kpis))
    produced.extend(_sobol(df, out, config, figure_kpis))
    produced.extend(_monte_carlo(df, out))
    produced.extend(_ablation(df, out))
    produced.extend(_optimizer(df, out))
    produced.extend(_benchmarks(df, out))

    versions = software_versions(); atomic_write_json(out / "software_versions.json", versions)
    study = store.get_study()
    manifest = {
        "study_id": study.get("study_id"), "study_name": study.get("name"),
        "created_at": study.get("created_at"), "finalized_at": utc_now(),
        "status_counts": counts, "config_hash": study.get("config_hash"),
        "hvac_engine_sha256": study.get("engine_hash"),
        "numerical_core": "hvac_v3_engine.py only",
        "configuration": config,
        "generated_tables": [str(p.relative_to(out)) for p in produced if p.exists()],
        "generated_figures": [str(p.relative_to(out)) for p in (out / "figures").glob("*")],
        "software_versions": versions,
    }
    atomic_write_json(out / "study_manifest.json", manifest)

    md = f"""# HVAC v3 Sensitivity Study — {study.get('name')}

## Reproducibility statement

All HVAC-system outputs were generated exclusively by `hvac_v3_engine.py`. The standalone runner handled experimental design, checkpointing, retries, statistical indices, and exports; it did not replace or duplicate the HVAC physics.

- Study ID: `{study.get('study_id')}`
- Configuration SHA-256: `{study.get('config_hash')}`
- HVAC engine SHA-256: `{study.get('engine_hash')}`
- Completed evaluations: {counts['completed']}
- Failed evaluations: {counts['failed']}
- Finalized: {manifest['finalized_at']}

## Analyses

The configured pipeline includes parameter-connectivity testing, signed OAT sensitivity, Morris global screening, Sobol first- and total-order indices with bootstrap confidence intervals, paired Monte Carlo uncertainty across S0–S3, S3 ablation, optimizer robustness, and benchmark stress cases. Only enabled analyses with completed evaluations are reported in the result tables.

## Manuscript-use guidance

Report the parameter definitions and distributions from `study_config.json`; the exact software environment from `software_versions.json`; the engine and configuration checksums from `study_manifest.json`; failed-run counts from `failed_evaluations.csv`; and convergence evidence from `sobol_convergence.csv`. Interpret sensitivity indices only after checking `parameter_connectivity.csv` and the confidence intervals.
"""
    (out / "manuscript_methods_and_reproducibility.md").write_text(md, encoding="utf-8")

    # Consolidated workbook for reviewers/supervisors.
    xlsx = out / "sensitivity_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        for csv_path in sorted(out.glob("*.csv")):
            try:
                sheet = csv_path.stem[:31]
                pd.read_csv(csv_path).to_excel(writer, sheet_name=sheet, index=False)
            except Exception:
                continue

    zip_path = study_dir / f"{study.get('study_id', 'study')}_results.zip"
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(study_dir / "study_config.json", "study_config.json")
        zf.write(study_dir / "study.sqlite3", "study.sqlite3")
        for p in out.rglob("*"):
            if p.is_file(): zf.write(p, p.relative_to(study_dir))
    store.set_study_status("completed" if counts["failed"] == 0 else "completed_with_failures")
    store.event("Post-processing and manuscript exports completed.", data={"zip": str(zip_path)})
    return {"results_dir": str(out), "zip_path": str(zip_path), "counts": counts}
