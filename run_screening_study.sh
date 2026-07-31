#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
STUDY=$(python sensitivity_runner.py init --config configs/study_config_screening.json)
echo "Study: $STUDY"
python sensitivity_supervisor.py --study "$STUDY" --workers 1 --batch-size 3
