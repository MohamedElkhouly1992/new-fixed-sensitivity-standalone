# HVAC v3 Standalone Sensitivity Research Runner

This application imports `hvac_v3_engine.py` as its **only HVAC numerical core** and moves long calculations out of Streamlit. Streamlit creates study plans, launches a separate supervised process, monitors SQLite checkpoints, and displays completed results.

## Reliability design

- Every model evaluation is a separate durable SQLite record.
- Completed outputs are committed immediately using full SQLite synchronization and WAL journaling.
- Repeated parameter/strategy/seed combinations reuse a checksum-addressed result cache.
- An interrupted `running` evaluation is automatically returned to `pending` after the stale timeout.
- The supervisor runs bounded worker processes, so memory is released after every batch.
- Failed evaluations are retried up to the configured limit.
- Results include the HVAC engine checksum, configuration checksum, software versions, seed registry, failure log, and full evaluation database.

This is interruption-tolerant rather than physically uninterruptible. A power loss may stop the active evaluation, but previous completed cases remain available and the study resumes from the unfinished case.

## Quick start — graphical interface

```bash
python -m pip install -r requirements.txt
python -m streamlit run sensitivity_dashboard.py
```

Windows users can run `run_dashboard.bat`.

1. Open **Create Study**.
2. Select the smoke, screening, or manuscript profile.
3. Create the study plan.
4. Open **Monitor / Resume**.
5. Start the supervisor.
6. Close the browser if needed. On a local computer, the separate supervisor continues.
7. Reopen the dashboard to monitor or resume.

## Command-line execution

```bash
python sensitivity_runner.py init --config configs/study_config_screening.json
python sensitivity_supervisor.py --study studies/<study-id> --workers 1 --batch-size 3
```

Status and manual recovery:

```bash
python sensitivity_runner.py status --study studies/<study-id>
python sensitivity_runner.py reset-stale --study studies/<study-id> --stale-minutes 30
python sensitivity_runner.py finalize --study studies/<study-id> --force
```

## Analyses

- Parameter connectivity
- Signed OAT sensitivity and normalized elasticity
- Morris μ, μ*, and σ screening
- Sobol S1 and ST indices
- Sobol bootstrap confidence intervals
- Sobol sample-size convergence table
- Paired Monte Carlo/LHS uncertainty across S0–S3
- Strategy-best probabilities
- Paired S3-versus-S0 distributions
- S3 mechanism ablation
- S3 optimizer population/iteration/seed robustness
- Benchmark stress cases

## Manuscript outputs

Each completed study produces:

- `all_evaluations.csv`
- `parameter_connectivity.csv`
- `oat_sensitivity_all_kpis.csv`
- `morris_elementary_effects.csv`
- `morris_indices.csv`
- `sobol_indices.csv`
- `sobol_convergence.csv`
- `monte_carlo_summary.csv`
- `strategy_ranking_probabilities.csv`
- `paired_S3_vs_S0.csv`
- `s3_ablation.csv`
- `optimizer_robustness_summary.csv`
- `benchmark_cases.csv`
- `random_seed_registry.csv`
- `failed_evaluations.csv`
- `software_versions.json`
- `study_manifest.json`
- `sensitivity_results.xlsx`
- 600-dpi PNG and editable SVG figures
- one complete result ZIP

## Study-size warning

For `k` parameters, Sobol requires `N × (k + 2)` official HVAC evaluations. The manuscript profile is intentionally expensive. Run connectivity and Morris first, then disable negligible parameters before the final Sobol study.

## No ChillerPlant dependency

The package does not read or use `ChillerPlant.csv`.
