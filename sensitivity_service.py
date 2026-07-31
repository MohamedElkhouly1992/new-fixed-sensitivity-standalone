from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json
import os
import shutil
import traceback
import uuid

from sensitivity_common import atomic_write_json, file_sha256, json_hash, slug, utc_now
from sensitivity_design import build_plan, enabled_specs
from sensitivity_model import OfficialHVACModel
from sensitivity_store import StudyStore


def load_config(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for required in ["study_name", "building", "hvac_config", "simulation", "weather", "scenario", "parameters", "analysis"]:
        if required not in data:
            raise ValueError(f"Configuration is missing required section: {required}")
    enabled_specs(data)
    return data


def initialize_study(config_path: str | Path, package_root: str | Path, studies_root: str | Path | None = None) -> Path:
    package_root = Path(package_root).resolve()
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    studies_root = Path(studies_root or config.get("studies_root", package_root / "studies"))
    if not studies_root.is_absolute(): studies_root = package_root / studies_root
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    study_id = f"{slug(config['study_name'])}_{stamp}_{uuid.uuid4().hex[:6]}"
    study_dir = studies_root / study_id
    study_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(study_dir / "study_config.json", config)
    shutil.copy2(package_root / "hvac_v3_engine.py", study_dir / "hvac_v3_engine_snapshot.py")

    engine_hash = file_sha256(package_root / "hvac_v3_engine.py")
    config_hash = json_hash(config)
    model = OfficialHVACModel(config, package_root)
    plan = build_plan(config, model.model_signature + "|" + engine_hash)
    store = StudyStore(study_dir); store.initialize()
    store.create_study(study_id=study_id, name=config["study_name"], config=config, config_hash=config_hash, engine_hash=engine_hash)
    inserted = store.insert_evaluations(plan)
    store.event("Study initialized.", data={"planned_evaluations": len(plan), "inserted": inserted, "model_signature": model.model_signature})
    store.set_study_status("ready")
    atomic_write_json(study_dir / "plan_summary.json", {"study_id": study_id, "planned_evaluations": len(plan), "methods": sorted(set(p["method"] for p in plan)), "engine_hash": engine_hash, "config_hash": config_hash})
    return study_dir


def run_batch(study_dir: str | Path, package_root: str | Path, batch_size: int = 5, max_attempts: int = 3, stale_minutes: int = 120, worker_id: str | None = None) -> dict[str, Any]:
    study_dir = Path(study_dir).resolve(); package_root = Path(package_root).resolve()
    store = StudyStore(study_dir); store.initialize()
    recovered = store.reset_stale(stale_minutes=stale_minutes)
    if recovered: store.event(f"Recovered {recovered} stale evaluations.", level="WARNING")
    config = json.loads((study_dir / "study_config.json").read_text(encoding="utf-8"))
    study_meta = store.get_study()
    current_engine_hash = file_sha256(package_root / "hvac_v3_engine.py")
    current_config_hash = json_hash(config)
    if current_engine_hash != study_meta.get("engine_hash"):
        raise RuntimeError(
            "hvac_v3_engine.py changed after this study was initialized. "
            "Resume with the original engine version or create a new study; silent cross-version reuse is prohibited."
        )
    if current_config_hash != study_meta.get("config_hash"):
        raise RuntimeError(
            "study_config.json changed after planning. Create a new study so the deterministic sample design, "
            "configuration checksum, and model evaluations remain consistent."
        )
    model = OfficialHVACModel(config, package_root)
    worker_id = worker_id or f"pid-{os.getpid()}"
    completed = failed = cached = 0
    store.set_study_status("running")
    for _ in range(max(1, int(batch_size))):
        row = store.claim_next(worker_id, max_attempts=max_attempts)
        if row is None: break
        try:
            cached_output = store.cache_get(row["cache_key"])
            if cached_output is not None:
                store.complete(row["id"], cached_output, cached=True); completed += 1; cached += 1
                continue
            output = model.evaluate(row)
            store.cache_put(row["cache_key"], output)
            store.complete(row["id"], output)
            completed += 1
        except Exception:
            error = traceback.format_exc()
            store.fail(row["id"], error)
            store.event(f"Evaluation {row['id']} failed.", level="ERROR", data={"sample_key": row["sample_key"], "error": error[-4000:]})
            failed += 1
    counts = store.counts()
    if counts["pending"] == 0 and counts["running"] == 0 and counts["failed"] == 0:
        store.set_study_status("evaluations_complete")
    elif counts["pending"] == 0 and counts["running"] == 0 and counts["failed"] > 0:
        # Failed rows with remaining attempts can be reclaimed by the next batch.
        retryable = any(r["attempts"] < max_attempts for r in store.evaluations("failed"))
        store.set_study_status("running" if retryable else "evaluations_complete_with_failures")
    return {"completed_in_batch": completed, "failed_in_batch": failed, "cached_in_batch": cached, "counts": counts, "worker_id": worker_id}
