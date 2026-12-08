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
$MAIN prepare_pbs.py || $MAIN prepare_pbs.py --snapshot   # falls back to the shipped snapshot if PBS changed its site

$MAIN run_main.py
$TFM run_timesfm.py
$MOI run_moirai.py

$MAIN evaluate.py
$MAIN figures.py
