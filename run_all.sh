#!/usr/bin/env bash
# Reproduce every table and figure. Assumes three environments (see README):
#   .venv-main (requirements-main.txt), .venv-timesfm, .venv-moirai (Python 3.11).
set -euo pipefail
cd "$(dirname "$0")/src"
MAIN=${MAIN_PY:-../.venv-main/bin/python}
TFM=${TIMESFM_PY:-../.venv-timesfm/bin/python}
MOI=${MOIRAI_PY:-../.venv-moirai/bin/python}

$MAIN prepare_pakistan.py
$MAIN prepare_hm.py
$MAIN prepare_pbs.py --snapshot   # the shipped snapshot fixes the series; run prepare_pbs.py without --snapshot to re-scrape PBS

$MAIN run_main.py
$TFM run_timesfm.py
$MOI run_moirai.py
# Chronos-3-large and TimesFM-3.0 run on a GPU forecasting API; skipped unless TIMESERIES_API_URL and TIMESERIES_API_KEY are set.
if [ -n "${TIMESERIES_API_KEY:-}" ] && [ -n "${TIMESERIES_API_URL:-}" ]; then $MAIN run_api.py; else echo "API not configured: skipping run_api.py"; fi

$MAIN evaluate.py
$MAIN figures.py
