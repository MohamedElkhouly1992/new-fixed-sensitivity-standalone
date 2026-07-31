from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
import json
import tempfile

from sensitivity_service import initialize_study, run_batch
from sensitivity_postprocess import finalize_study
from sensitivity_store import StudyStore

ROOT = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix="hvac_sensitivity_smoke_") as tmp:
    study = initialize_study(ROOT / "configs/study_config_smoke.json", ROOT, tmp)
    store = StudyStore(study)
    while True:
        counts = store.counts()
        if counts["pending"] == 0 and counts["running"] == 0 and counts["failed"] == 0:
            break
        run_batch(study, ROOT, batch_size=1, max_attempts=2)
    result = finalize_study(study)
    assert Path(result["zip_path"]).exists()
    assert (Path(result["results_dir"]) / "parameter_connectivity.csv").exists()
    print("INSTALLATION VALIDATION PASSED")
    print(json.dumps(result, indent=2))
