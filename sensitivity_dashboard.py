from __future__ import annotations

import os
for _name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ.setdefault(_name, "1")

from pathlib import Path
import json
import signal
import subprocess
import sys
import time

# Make the repository root importable before loading the root-level sensitivity modules.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

try:
    from sensitivity_service import initialize_study
    from sensitivity_store import StudyStore
except ModuleNotFoundError as exc:
    st.set_page_config(page_title="HVAC v3 Sensitivity Runner — Deployment Error", layout="wide")
    st.error("The deployment is incomplete: one or more required root-level sensitivity modules are missing.")
    required = [
        "sensitivity_common.py", "sensitivity_design.py", "sensitivity_model.py",
        "sensitivity_postprocess.py", "sensitivity_service.py", "sensitivity_store.py",
        "hvac_v3_engine.py", "sensitivity_dashboard.py", "streamlit_app.py",
    ]
    missing = [name for name in required if not (ROOT / name).exists()]
    st.code("\n".join(required))
    if missing:
        st.warning("Missing files: " + ", ".join(missing))
    st.info("Upload every file from the root-flat deployment ZIP directly to the GitHub repository root. No sensitivity_app/ directory is required in this version.")
    st.exception(exc)
    st.stop()
STUDIES_ROOT = ROOT / "studies"
STUDIES_ROOT.mkdir(exist_ok=True)

st.set_page_config(page_title="HVAC v3 Standalone Sensitivity Runner", layout="wide")
st.title("HVAC v3 Standalone Sensitivity Research Runner")
st.caption("Streamlit is only the study-control and monitoring interface. Long HVAC calculations run in a separate supervised Python process and are checkpointed in SQLite.")


def list_studies() -> list[Path]:
    return sorted([p for p in STUDIES_ROOT.iterdir() if p.is_dir() and (p / "study.sqlite3").exists()], key=lambda p: p.stat().st_mtime, reverse=True)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def launch_supervisor(study: Path, workers: int, batch_size: int) -> int:
    log_path = study / "supervisor.log"
    log = log_path.open("a", encoding="utf-8", buffering=1)
    cmd = [sys.executable, str(ROOT / "sensitivity_supervisor.py"), "--study", str(study), "--workers", str(workers), "--batch-size", str(batch_size)]
    kwargs = {"cwd": str(ROOT), "stdout": log, "stderr": subprocess.STDOUT}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    return int(proc.pid)


tab_create, tab_monitor, tab_results, tab_guide = st.tabs(["Create Study", "Monitor / Resume", "Results", "Guide"])

with tab_create:
    st.subheader("Create a deterministic, resumable study")
    profiles = {
        "Cloud/local screening": ROOT / "configs" / "study_config_screening.json",
        "Manuscript full study": ROOT / "configs" / "study_config_manuscript.json",
        "Minimal smoke test": ROOT / "configs" / "study_config_smoke.json",
    }
    profile_name = st.selectbox("Configuration profile", list(profiles))
    config_path = profiles[profile_name]
    config_text = st.text_area("Study configuration JSON", config_path.read_text(encoding="utf-8"), height=520)
    c1, c2 = st.columns(2)
    if c1.button("Validate configuration", type="secondary"):
        try:
            parsed = json.loads(config_text)
            st.success(f"Valid JSON: {parsed.get('study_name', 'unnamed study')}")
        except Exception as exc:
            st.error(str(exc))
    if c2.button("Create study plan", type="primary"):
        try:
            parsed = json.loads(config_text)
            temp = ROOT / "configs" / "_dashboard_current_config.json"
            temp.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
            study = initialize_study(temp, ROOT, STUDIES_ROOT)
            st.session_state["selected_study"] = str(study)
            st.success(f"Study created: {study.name}")
            st.rerun()
        except Exception as exc:
            st.exception(exc)

with tab_monitor:
    studies = list_studies()
    if not studies:
        st.info("Create a study first.")
    else:
        selected_default = st.session_state.get("selected_study")
        index = next((i for i, p in enumerate(studies) if str(p) == selected_default), 0)
        study = st.selectbox("Study", studies, index=index, format_func=lambda p: p.name)
        st.session_state["selected_study"] = str(study)
        store = StudyStore(study)
        counts = store.counts(); total = max(counts["total"], 1); done = counts["completed"] + counts["failed"]
        st.progress(min(done / total, 1.0), text=f"{done:,} / {counts['total']:,} finalized evaluations")
        cols = st.columns(5)
        for col, key in zip(cols, ["total", "pending", "running", "completed", "failed"]):
            col.metric(key.title(), f"{counts[key]:,}")
        method_df = pd.DataFrame(store.method_counts())
        if not method_df.empty:
            st.dataframe(method_df.pivot_table(index="method", columns="status", values="n", fill_value=0), width="stretch")

        pid_file = study / "supervisor.pid"
        pid = int(pid_file.read_text().strip()) if pid_file.exists() and pid_file.read_text().strip().isdigit() else None
        running = bool(pid and pid_alive(pid))
        st.write(f"Supervisor status: **{'running' if running else 'stopped'}**" + (f" (PID {pid})" if pid else ""))
        c1, c2, c3, c4 = st.columns(4)
        workers = int(c1.number_input("Worker processes", min_value=1, max_value=8, value=1, step=1))
        batch_size = int(c2.number_input("Evaluations per worker process", min_value=1, max_value=50, value=3, step=1))
        if c3.button("Start / Resume supervisor", type="primary", disabled=running):
            try:
                (study / "STOP").unlink(missing_ok=True)
                new_pid = launch_supervisor(study, workers, batch_size)
                st.success(f"Supervisor started with PID {new_pid}.")
                time.sleep(0.5); st.rerun()
            except Exception as exc:
                st.exception(exc)
        if c4.button("Stop after current evaluation", disabled=not running):
            (study / "STOP").write_text("stop", encoding="utf-8")
            st.warning("STOP flag created. Workers finish their current evaluations, then the supervisor exits.")

        st.markdown("### Supervisor log")
        log_path = study / "supervisor.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace")[-30000:] if log_path.exists() else "No log yet."
        st.code(log_text, language="text")
        if st.button("Refresh status"):
            st.rerun()

with tab_results:
    studies = list_studies()
    if not studies:
        st.info("No studies are available.")
    else:
        study = st.selectbox("Result study", studies, key="result_study", format_func=lambda p: p.name)
        store = StudyStore(study)
        st.json({"study": store.get_study(), "counts": store.counts()})
        result_dir = study / "results"
        zip_files = list(study.glob("*_results.zip"))
        if zip_files:
            with zip_files[0].open("rb") as fh:
                st.download_button("Download complete manuscript-results ZIP", fh, file_name=zip_files[0].name)
        if result_dir.exists():
            csvs = sorted(result_dir.glob("*.csv"))
            selected_csv = st.selectbox("Preview result table", csvs, format_func=lambda p: p.name) if csvs else None
            if selected_csv:
                st.dataframe(pd.read_csv(selected_csv).head(1000), width="stretch")
                with selected_csv.open("rb") as fh:
                    st.download_button(f"Download {selected_csv.name}", fh, file_name=selected_csv.name)
            images = sorted((result_dir / "figures").glob("*.png")) if (result_dir / "figures").exists() else []
            for image in images[:20]:
                st.image(str(image), caption=image.name, width="stretch")
        else:
            st.info("Results are generated automatically after all evaluations finish.")

with tab_guide:
    st.markdown("""
### Recommended workflow

1. Create a **Minimal smoke test** and verify the core import and checkpoint database.
2. Create the **Cloud/local screening** profile for connectivity, OAT, Morris screening, and low-cost Sobol/Monte Carlo checks.
3. Use Morris to select the influential subset.
4. Edit the **Manuscript full study** profile so Sobol includes only the justified influential parameters.
5. Start the supervisor. Closing the browser does not stop a locally launched supervisor.
6. After interruption or restart, reopen this dashboard and press **Start / Resume supervisor**. Completed evaluations are read from SQLite and are not repeated.

### Reliability boundary

The runner is interruption-tolerant, not physically uninterruptible. Power loss or operating-system termination can stop the active evaluation. Every previously completed evaluation remains durable, and stale `running` rows are returned to `pending` automatically. Final large studies should run on a local workstation or dedicated server rather than Streamlit Community Cloud.

### Numerical authority

The runner imports `hvac_v3_engine.py` directly. It uses `simulate_combo(..., summary_only=True)` for every model evaluation. Sensitivity algorithms and exports are outside the numerical core and do not replace HVAC equations.
""")
