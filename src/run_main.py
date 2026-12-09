"""Chronos family (zero-shot, with/without event covariates) + statsforecast baselines.
Usage: python run_main.py [dataset ...]"""
import sys, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from chronos import Chronos2Pipeline, Chronos3Pipeline
from statsforecast import StatsForecast
from statsforecast.utils import ConformalIntervals
from statsforecast.models import SeasonalNaive, Naive, WindowAverage, AutoETS, AutoARIMA, AutoTheta
from config import DATASETS, QUANTILES
import data

FOUNDATION = {"chronos-3-small": ("amazon/chronos-3-small", Chronos3Pipeline),
              "chronos-3-mini": ("amazon/chronos-3-mini", Chronos3Pipeline),
              "chronos-2": ("amazon/chronos-2", Chronos2Pipeline)}
EVENTS = ["pre_eid_rush", "eid_shutdown", "ramadan", "big_sale"]
COVARIATE_RUNS = {  # only for datasets that carry event covariates
    "chronos-3-small+eid_old": ("chronos-3-small", ["eid_window_old"]),
    "chronos-3-small+eid_split": ("chronos-3-small", ["pre_eid_rush", "eid_shutdown"]),
    "chronos-3-small+ramadan": ("chronos-3-small", ["ramadan"]),
    "chronos-3-small+big_sale": ("chronos-3-small", ["big_sale"]),
    "chronos-3-small+eid_split+ramadan": ("chronos-3-small", ["pre_eid_rush", "eid_shutdown", "ramadan"]),
    "chronos-3-small+eid_split+big_sale": ("chronos-3-small", ["pre_eid_rush", "eid_shutdown", "big_sale"]),
    "chronos-3-small+events": ("chronos-3-small", EVENTS),
    "chronos-2+events": ("chronos-2", EVENTS),
}


def foundation(pipe, ctx, H, fut=None, cols=()):
    # cross_learning=False (default): every series is forecast on its own, as TimesFM and Moirai do (Chronos-3's own default is True)
    kw = dict(prediction_length=H, quantile_levels=QUANTILES, id_column="id", timestamp_column="timestamp", target="target",
              cross_learning=data.cross_learning())
    if fut is not None:
        kw["future_df"] = fut
    p = pipe.predict_df(ctx[["id", "timestamp", "target", *cols]], **kw)
    p["timestamp"] = pd.to_datetime(p["timestamp"])
    return p.rename(columns={str(q): f"q{q}" for q in QUANTILES})[["id", "timestamp", "q0.1", "q0.5", "q0.9"]]


def classical(ctx, c):
    M, H = c["M"], c["H"]
    models = {"Seasonal naive": SeasonalNaive(season_length=M), "Naive": Naive(),
              "Window average": WindowAverage(window_size=4 * M if c["freq"] == "D" else M,
                                              prediction_intervals=ConformalIntervals(h=H, n_windows=2)),
              "AutoETS": AutoETS(season_length=M), "AutoARIMA": AutoARIMA(season_length=M), "AutoTheta": AutoTheta(season_length=M)}
    sf = StatsForecast(models=list(models.values()), freq=c["freq"], n_jobs=-1)
    f = sf.forecast(df=ctx.rename(columns={"id": "unique_id", "timestamp": "ds", "target": "y"})[["unique_id", "ds", "y"]],
                    h=H, level=[80]).reset_index()
    if "unique_id" not in f:
        f = f.rename(columns={"index": "unique_id"})
    out = {}
    for name, m in models.items():
        a = str(m)
        g = f[["unique_id", "ds", a, f"{a}-lo-80", f"{a}-hi-80"]].copy()
        g.columns = ["id", "timestamp", "q0.5", "q0.1", "q0.9"]
        out[name] = g
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(DATASETS)
    pipes = {k: cls.from_pretrained(repo, device_map="cpu") for k, (repo, cls) in FOUNDATION.items()}
    for name in names:
        c = DATASETS[name]; df = data.load(name); has_cov = "big_sale" in df.columns
        rows, t0 = [], time.time()
        for i, cut, ctx, test in data.splits(name, df):
            preds = {k: foundation(p, ctx, c["H"]) for k, p in pipes.items()}
            if has_cov:
                for k, (base, cols) in COVARIATE_RUNS.items():
                    preds[k] = foundation(pipes[base], ctx, c["H"], test[["id", "timestamp", *cols]], cols)
            preds.update(classical(ctx, c))
            for k, p in preds.items():
                rows.append(p.assign(dataset=name, model=k, origin=i, cutoff=cut))
            print(f"{name} origin {i + 1}/{c['n_origins']} ({time.time() - t0:.0f}s)", flush=True)
        data.save_forecasts(rows, name, "main")
