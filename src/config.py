"""Shared configuration: paths and the rolling-origin evaluation design."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SNAPSHOT = ROOT / "data" / "snapshot"   # small public-data snapshots shipped with the repo
RESULTS = ROOT / "results"
FORECASTS = RESULTS / "forecasts"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
for p in (RAW, PROCESSED, FORECASTS, TABLES, FIGURES):
    p.mkdir(parents=True, exist_ok=True)

QUANTILES = [0.1, 0.5, 0.9]

# name: frequency, horizon H, seasonal period M, stride between origins, number of origins,
#       Newey-West lag for Diebold-Mariano (overlap between consecutive windows)
DATASETS = {
    "pakistan_ecom": dict(freq="D", H=28, M=7, stride=14, n_origins=26, dm_lag=1),
    "hm_index":      dict(freq="D", H=28, M=7, stride=14, n_origins=26, dm_lag=1),
    "hm_product":    dict(freq="D", H=28, M=7, stride=14, n_origins=26, dm_lag=1),
    "pbs_monthly":   dict(freq="MS", H=6, M=12, stride=1, n_origins=25, dm_lag=5),
}
