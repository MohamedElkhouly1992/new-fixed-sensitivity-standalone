# Technical validation report

The delivered package was checked in the build environment as follows:

1. Python syntax compilation passed for `hvac_v3_engine.py`, the CLI runner, supervisor, Streamlit dashboard, validation script, and all `sensitivity_app` modules.
2. A real two-evaluation smoke study imported the supplied HVAC v3 engine, executed the official `simulate_combo(..., summary_only=True)` path, committed outputs to SQLite, resumed through the batch runner, generated the connectivity result table, created the manuscript export directory, and built the complete study ZIP.
3. A separate 45-evaluation integration study exercised connectivity, OAT, Morris, Sobol, paired Monte Carlo, S3 ablation, optimizer robustness, benchmark cases, two concurrent worker processes, checksum-addressed cache reuse, Excel export, 600-dpi PNG output, SVG output, manifest generation, and final result ZIP creation. All 45 official solver evaluations completed without failed rows.
4. The application rejects a changed HVAC engine or edited study configuration after planning, preventing silent cross-version or cross-configuration result mixing.
5. The package archive was integrity-tested after creation.

The graphical Streamlit server was not launched in the build container because Streamlit was not installed there. The dashboard source passed Python syntax compilation, and `requirements.txt` contains the required Streamlit dependency.
