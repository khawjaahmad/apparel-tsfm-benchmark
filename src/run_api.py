"""Chronos-3-large and TimesFM-3.0 through a self-hosted forecasting API (see README).
Needs TIMESERIES_API_URL and TIMESERIES_API_KEY in the environment; the key is never stored.
Usage: python run_api.py [dataset ...]"""
import os, sys, time, json, requests, pandas as pd
from config import DATASETS, QUANTILES, RESULTS
import data

URL = os.environ["TIMESERIES_API_URL"].rstrip("/")
S = requests.Session()
S.headers.update({"Authorization": f"Bearer {os.environ['TIMESERIES_API_KEY']}", "User-Agent": "apparel-tsfm-benchmark/1.0"})
EVENTS = ["pre_eid_rush", "eid_shutdown", "ramadan", "big_sale"]
QK = {f"q{q}": str(q) for q in QUANTILES}


def post(path, body, tries=4):
    for k in range(tries):
        try:
            r = S.post(f"{URL}{path}", json=body, timeout=100)
        except requests.RequestException as e:  # network error: wait and retry
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1)); continue
        if r.ok:
            return r.json()
        if r.status_code in (422, 401):
            raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"{r.status_code}: {r.text[:500]}")


def rows(df, cols):
    out = df[["id", "timestamp", *cols]].copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d")
    return out.rename(columns={"id": "item_id"}).to_dict("records")


def chronos_large(ctx, test, H, cols=()):
    body = {"context": rows(ctx, ["target", *cols]), "prediction_length": H, "quantile_levels": QUANTILES,
            "cross_learning": data.cross_learning()}  # off by default: each series on its own, as in run_main.py
    if cols:
        body["future"] = rows(test, list(cols))
    p = pd.DataFrame(post("/chronos/predict_df", body)["predictions"])
    p["timestamp"] = pd.to_datetime(p["timestamp"])
    return p.rename(columns={"item_id": "id", **{v: k for k, v in QK.items()}})[["id", "timestamp", *QK]]


def timesfm3(ctx, test, H, freq, cut, name, cols=()):
    ids = sorted(ctx.id.unique()); series = []
    for s in ids:
        g = ctx[ctx.id == s].sort_values("timestamp")
        item = {"target": g.target.tolist()}
        if cols:
            f = test[test.id == s].sort_values("timestamp")
            item["past_covariates"] = {c: g[c].tolist() for c in cols}
            item["future_covariates"] = {c: f[c].tolist() for c in cols}
        series.append(item if cols else item["target"])
    out = post("/forecast", {"model": "timesfm", "series": series, "horizon": H, "quantiles": QUANTILES})["timesfm"]["forecasts"]
    ts = pd.date_range(cut + data.offset(name, 1), periods=H, freq=freq)
    return pd.concat([pd.DataFrame({"id": s, "timestamp": ts, **{k: f["quantiles"][v] for k, v in QK.items()}})
                      for s, f in zip(ids, out)])


if __name__ == "__main__":
    info = {"health": S.get(f"{URL}/health", timeout=30).json(), "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "chronos": {"model": "amazon/chronos-3-large", "endpoint": "/chronos/predict_df", "cross_learning": data.cross_learning()},
            "timesfm": {"model": "google/timesfm-3.0-pytorch", "endpoint": "/forecast"}, "quantiles": QUANTILES}
    print(info)
    (RESULTS / ("api_run_info_cross_learning_on.json" if data.cross_learning() else "api_run_info.json")).write_text(json.dumps(info, indent=2))
    for name in sys.argv[1:] or list(DATASETS):
        c = DATASETS[name]; df = data.load(name); has_cov = "big_sale" in df.columns
        freq = "D" if c["freq"] == "D" else "MS"; out, t0 = [], time.time()
        for i, cut, ctx, test in data.splits(name, df):
            runs = {"chronos-3-large": chronos_large(ctx, test, c["H"]),
                    "timesfm-3.0": timesfm3(ctx, test, c["H"], freq, cut, name)}
            if has_cov:
                runs["chronos-3-large+events"] = chronos_large(ctx, test, c["H"], EVENTS)
                runs["timesfm-3.0+events"] = timesfm3(ctx, test, c["H"], freq, cut, name, EVENTS)
            for k, p in runs.items():
                out.append(p.assign(dataset=name, model=k, origin=i, cutoff=cut))
            print(f"api {name} origin {i + 1}/{c['n_origins']} ({time.time() - t0:.0f}s)", flush=True)
        data.save_forecasts(out, name, "api")
