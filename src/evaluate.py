"""Score all forecasts, summarise, and run significance tests with multiple-comparison correction."""
import glob, numpy as np, pandas as pd
from scipy import stats
from config import DATASETS, FORECASTS, TABLES, QUANTILES
import data

ZERO_SHOT = ["chronos-3-small", "chronos-3-mini", "chronos-2", "timesfm-2.5", "moirai-2.0-small", "chronos-3-large", "timesfm-3.0"]
SIZE_PAIRS = [("chronos-3-large", "chronos-3-small"), ("chronos-3-small", "chronos-3-mini"), ("timesfm-3.0", "timesfm-2.5")]
CLASSICAL = ["Seasonal naive", "Naive", "Window average", "AutoETS", "AutoARIMA", "AutoTheta"]


def pinball(y, q, tau):
    return np.maximum(tau * (y - q), (tau - 1) * (y - q))


def score(name):
    c = DATASETS[name]; df = data.load(name)
    fc = pd.concat([pd.read_csv(f, parse_dates=["timestamp", "cutoff"]) for f in glob.glob(str(FORECASTS / f"{name}__*.csv.gz"))])
    scale = {}
    for i, cut, ctx, _ in data.splits(name, df):
        for s, g in ctx.groupby("id"):
            y = g.target.to_numpy(); scale[(i, s)] = np.mean(np.abs(y[c["M"]:] - y[:-c["M"]]))
    m = fc.merge(df[["id", "timestamp", "target"]], on=["id", "timestamp"], how="left")
    assert m.target.notna().all()
    recs = []
    for (model, i, s), g in m.groupby(["model", "origin", "id"]):
        y, pt = g.target.to_numpy(), g["q0.5"].to_numpy(); e = np.abs(y - pt)
        assert len(g) == c["H"], (name, model, i, s, len(g))
        recs.append(dict(dataset=name, model=model, origin=i, series=s, MAE=e.mean(), MASE=e.mean() / scale[(i, s)],
                         abs_y=np.abs(y).sum(), sum_y=y.sum(), sum_pred=pt.sum(),
                         WQL_num=sum(2 * pinball(y, g[f"q{q}"].to_numpy(), q).sum() for q in QUANTILES) / len(QUANTILES),
                         cov80=np.mean((y >= g["q0.1"].to_numpy()) & (y <= g["q0.9"].to_numpy()))))
    return pd.DataFrame(recs)


def dm_test(d, lag):
    """Diebold-Mariano with Newey-West variance and Harvey-Leybourne-Newbold small-sample correction."""
    d = np.asarray(d, float); n = len(d); dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(lag + 1)]
    var = gam[0] + 2 * sum((1 - k / (lag + 1)) * gam[k] for k in range(1, lag + 1))
    h = lag + 1
    stat = dbar / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


def holm(p):
    p = np.asarray(p); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for rank, idx in enumerate(order):
        run = max(run, (len(p) - rank) * p[idx]); adj[idx] = min(1.0, run)
    return adj


def summarise(r):
    sn = r[r.model == "Seasonal naive"].set_index(["origin", "series"]).MAE
    r = r.assign(relMAE=r.MAE.values / sn.reindex(pd.MultiIndex.from_frame(r[["origin", "series"]])).values)
    g = r.groupby("model")
    return pd.DataFrame({
        "mean_MASE": g.MASE.mean(), "median_MASE": g.MASE.median(),
        "rel_MAE_vs_snaive": g.relMAE.apply(lambda x: np.exp(np.log(x.clip(1e-9)).mean())),
        "WQL": g.WQL_num.sum() / g.abs_y.sum(), "coverage80": g.cov80.mean(),
        "total_err_pct": g[["sum_pred", "sum_y"]].apply(lambda x: (np.abs(x.sum_pred - x.sum_y) / x.sum_y.replace(0, np.nan)).mean() * 100),
        "n": g.size()}).reset_index()


if __name__ == "__main__":
    allr, summ, dms, fried, covt, sizes = [], [], [], [], [], []
    for name in DATASETS:
        r = score(name); allr.append(r)
        s = summarise(r).assign(dataset=name).sort_values("mean_MASE"); summ.append(s)
        L = r.pivot_table(index="origin", columns="model", values="MASE", aggfunc="mean")  # per-origin loss
        lag = DATASETS[name]["dm_lag"]
        best = min([m for m in CLASSICAL if m in L], key=lambda m: L[m].mean())
        rows = []
        for m in [z for z in ZERO_SHOT if z in L]:
            for b in dict.fromkeys([best, "Seasonal naive"]):
                st, p = dm_test(L[m] - L[b], lag)
                rows.append(dict(dataset=name, model=m, baseline=b, mean_MASE=L[m].mean(), baseline_MASE=L[b].mean(),
                                 pct_change=(L[m].mean() / L[b].mean() - 1) * 100, DM=st, p=p, origins_better=int((L[m] < L[b]).sum()), origins=len(L)))
        t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); dms.append(t)
        # Friedman test across zero-shot + classical models, blocks = origins
        cols = [m for m in ZERO_SHOT + CLASSICAL if m in L]
        fs, fp = stats.friedmanchisquare(*[L[m] for m in cols])
        ranks = L[cols].rank(axis=1).mean().sort_values()
        fried.append(pd.DataFrame({"dataset": name, "model": ranks.index, "avg_rank": ranks.values, "friedman_chi2": fs, "friedman_p": fp}))
        covs = [m for m in L if "+" in m]
        if covs:  # event-covariate ablation vs the same model without covariates
            rows = []
            for m in covs:
                base = m.split("+")[0]; st, p = dm_test(L[m] - L[base], lag)
                rows.append(dict(dataset=name, model=m, vs=base, mean_MASE=L[m].mean(), base_MASE=L[base].mean(),
                                 pct_change=(L[m].mean() / L[base].mean() - 1) * 100, DM=st, p=p, origins_better=int((L[m] < L[base]).sum())))
            ct = pd.DataFrame(rows); ct["p_holm"] = holm(ct.p); covt.append(ct)
        sz = []  # does the bigger model of a family beat the smaller one?
        for big, small in SIZE_PAIRS:
            if big in L and small in L:
                st, p = dm_test(L[big] - L[small], lag)
                sz.append(dict(dataset=name, bigger=big, smaller=small, MASE_bigger=L[big].mean(), MASE_smaller=L[small].mean(),
                               pct_change=(L[big].mean() / L[small].mean() - 1) * 100, DM=st, p=p, origins_better=int((L[big] < L[small]).sum())))
        sizes.extend(sz)
    pd.concat(allr).to_csv(TABLES / "scores_per_series_origin.csv", index=False)
    st = pd.DataFrame(sizes); st["p_holm"] = holm(st.p); st.to_csv(TABLES / "size_tests_holm.csv", index=False)
    print(st.round(4).to_string(index=False))
    summ = pd.concat(summ); summ.to_csv(TABLES / "summary.csv", index=False)
    dms = pd.concat(dms); dms["p_holm_global"] = holm(dms.p); dms.to_csv(TABLES / "dm_tests_holm.csv", index=False)
    pd.concat(fried).to_csv(TABLES / "friedman_ranks.csv", index=False)
    if covt: pd.concat(covt).to_csv(TABLES / "covariate_tests_holm.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(summ.round(3).to_string(index=False)); print(dms.round(4).to_string(index=False))
    if covt: print(pd.concat(covt).round(4).to_string(index=False))
    print(pd.concat(fried).groupby("dataset")[["friedman_chi2", "friedman_p"]].first())
