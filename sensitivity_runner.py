from __future__ import annotations

import os
for _name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ.setdefault(_name, "1")

from pathlib import Path
import argparse
import json
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sensitivity_postprocess import finalize_study
from sensitivity_service import initialize_study, run_batch
from sensitivity_store import StudyStore



def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone, resumable HVAC v3 sensitivity runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create a deterministic study plan and SQLite checkpoint database")
    p_init.add_argument("--config", required=True)
    p_init.add_argument("--studies-root", default=None)

    p_run = sub.add_parser("run-batch", help="Run a bounded batch of pending evaluations")
    p_run.add_argument("--study", required=True)
    p_run.add_argument("--batch-size", type=int, default=5)
    p_run.add_argument("--max-attempts", type=int, default=3)
    p_run.add_argument("--stale-minutes", type=int, default=120)
    p_run.add_argument("--worker-id", default=None)

    p_status = sub.add_parser("status", help="Print current checkpoint status")
    p_status.add_argument("--study", required=True)

    p_finalize = sub.add_parser("finalize", help="Generate tables, figures, workbook, manifest, and result ZIP")
    p_finalize.add_argument("--study", required=True)
    p_finalize.add_argument("--force", action="store_true")

    p_reset = sub.add_parser("reset-stale", help="Return stale running evaluations to pending")
    p_reset.add_argument("--study", required=True)
    p_reset.add_argument("--stale-minutes", type=int, default=120)

    args = parser.parse_args()
    if args.command == "init":
        study = initialize_study(args.config, PACKAGE_ROOT, args.studies_root)
        print(study)
    elif args.command == "run-batch":
        print(json.dumps(run_batch(args.study, PACKAGE_ROOT, args.batch_size, args.max_attempts, args.stale_minutes, args.worker_id), indent=2))
    elif args.command == "status":
        store = StudyStore(args.study)
        print(json.dumps({"study": store.get_study(), "counts": store.counts(), "methods": store.method_counts()}, indent=2, default=str))
    elif args.command == "finalize":
        print(json.dumps(finalize_study(args.study, force=args.force), indent=2, default=str))
    elif args.command == "reset-stale":
        print(StudyStore(args.study).reset_stale(args.stale_minutes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
