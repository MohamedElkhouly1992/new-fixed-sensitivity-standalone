from __future__ import annotations

import os
for _name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ.setdefault(_name, "1")

from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sensitivity_postprocess import finalize_study
from sensitivity_store import StudyStore



def run_worker(study: Path, batch_size: int, max_attempts: int, worker_index: int) -> int:
    cmd = [sys.executable, str(PACKAGE_ROOT / "sensitivity_runner.py"), "run-batch", "--study", str(study), "--batch-size", str(batch_size), "--max-attempts", str(max_attempts), "--worker-id", f"supervisor-{os.getpid()}-w{worker_index}"]
    return subprocess.run(cmd, cwd=PACKAGE_ROOT).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Crash-recovering supervisor for HVAC sensitivity studies")
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--restart-delay", type=float, default=2.0)
    args = parser.parse_args()
    study = Path(args.study).resolve()
    store = StudyStore(study)
    (study / "supervisor.pid").write_text(str(os.getpid()), encoding="utf-8")
    store.event("Supervisor started.", data={"pid": os.getpid(), "workers": args.workers, "batch_size": args.batch_size})
    try:
        while True:
            if (study / "STOP").exists():
                store.event("Supervisor stopped by STOP flag.", level="WARNING")
                return 2
            counts = store.counts()
            retryable = any(r["attempts"] < args.max_attempts for r in store.evaluations("failed"))
            if counts["pending"] == 0 and counts["running"] == 0 and not retryable:
                break
            processes = []
            for i in range(max(1, args.workers)):
                cmd = [sys.executable, str(PACKAGE_ROOT / "sensitivity_runner.py"), "run-batch", "--study", str(study), "--batch-size", str(args.batch_size), "--max-attempts", str(args.max_attempts), "--worker-id", f"supervisor-{os.getpid()}-w{i}"]
                processes.append(subprocess.Popen(cmd, cwd=PACKAGE_ROOT))
            codes = [p.wait() for p in processes]
            remaining_running = store.counts()["running"]
            if any(code != 0 for code in codes) or remaining_running:
                recovered = store.reset_all_running("Recovered after worker batch termination.")
                store.event(
                    "Worker batch termination recovery applied; supervisor will retry.",
                    level="ERROR" if any(code != 0 for code in codes) else "WARNING",
                    data={"return_codes": codes, "recovered_running": recovered},
                )
            time.sleep(max(0.1, args.restart_delay))
        result = finalize_study(study, force=True)
        print(json.dumps(result, indent=2))
        return 0
    finally:
        try: (study / "supervisor.pid").unlink()
        except FileNotFoundError: pass


if __name__ == "__main__":
    raise SystemExit(main())
