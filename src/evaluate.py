"""Score all forecasts, summarise, and run significance tests with multiple-comparison correction."""
import glob, numpy as np, pandas as pd
from scipy import stats
from config import DATASETS, FORECASTS, TABLES, QUANTILES, RESULTS
import data

ZERO_SHOT = ["chronos-3-small", "chronos-3-mini", "chronos-2", "timesfm-2.5", "moirai-2.0-small", "chronos-3-large", "timesfm-3.0"]
SIZE_PAIRS = [("chronos-3-large", "chronos-3-small"), ("chronos-3-small", "chronos-3-mini"), ("timesfm-3.0", "timesfm-2.5")]
FMT = "%.5g"  # 5 significant digits keeps tiny p-values readable
CLASSICAL = ["Seasonal naive", "Naive", "Window average", "AutoETS", "AutoARIMA", "AutoTheta"]


def pinball(y, q, tau):
    return np.maximum(tau * (y - q), (tau - 1) * (y - q))


def score(name, folder=FORECASTS):
    c = DATASETS[name]; df = data.load(name)
    fc = pd.concat([pd.read_csv(f, parse_dates=["timestamp", "cutoff"]) for f in glob.glob(str(folder / f"{name}__*.csv.gz"))])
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
                         cov80=np.mean((y >= g["q0.1"].to_numpy()) & (y <= g["q0.9"].to_numpy())),
                         cov80_strict=np.mean((y > g["q0.1"].to_numpy()) & (y < g["q0.9"].to_numpy()))))
    return pd.DataFrame(recs)


def dm_test(d, lag):
    """Diebold-Mariano test with Newey-West variance (Bartlett weights, autocovariances divided by n, truncation lag =
    overlap of the forecast windows) and the Harvey-Leybourne-Newbold small-sample correction, t with n-1 df.
    (The equal-weight DM variance can shrink towards zero with few origins and a long overlap, as on the monthly data.)"""
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    gam = [np.sum(e[k:] * e[:n - k]) / n for k in range(lag + 1)]
    var = gam[0] + 2 * sum((1 - k / (lag + 1)) * gam[k] for k in range(1, lag + 1))
    h = lag + 1
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


def sign_test(d):
    """Supplementary two-sided sign test on per-origin loss differences (ties dropped). It ignores the overlap
    between origins, so it is anti-conservative; it is reported only as a check on consistency."""
    d = np.asarray(d, float); d = d[d != 0]
    return stats.binomtest(int((d < 0).sum()), len(d), 0.5).pvalue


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
        "WQL": g.WQL_num.sum() / g.abs_y.sum(), "coverage80": g.cov80.mean(), "coverage80_strict": g.cov80_strict.mean(),
        "total_err_pct": g[["sum_pred", "sum_y"]].apply(lambda x: (np.abs(x.sum_pred - x.sum_y) / x.sum_y.replace(0, np.nan)).mean() * 100),
        "n": g.size()}).reset_index()


if __name__ == "__main__":
    allr, summ, dms, fried, covt, sizes = [], [], [], [], [], []
    for name in DATASETS:
        r = score(name); allr.append(r)
        s = summarise(r).assign(dataset=name).sort_values("mean_MASE"); summ.append(s)
        L = r.pivot_table(index="origin", columns="model", values="MASE", aggfunc="mean")  # per-origin loss
        lag = DATASETS[name]["dm_lag"]
        rows = []  # every zero-shot model against every classical baseline (no baseline is picked on test data)
        for m in [z for z in ZERO_SHOT if z in L]:
            for b in [b for b in CLASSICAL if b in L]:
                st, p = dm_test(L[m] - L[b], lag)
                rows.append(dict(dataset=name, model=m, baseline=b, mean_MASE=L[m].mean(), baseline_MASE=L[b].mean(),
                                 pct_change=(L[m].mean() / L[b].mean() - 1) * 100, DM=st, p=p, origins_better=int((L[m] < L[b]).sum()), origins=len(L),
                                 sign_p=sign_test(L[m] - L[b])))
        t = pd.DataFrame(rows); t["p_holm"] = holm(t.p); t["sign_p_holm"] = holm(t.sign_p); dms.append(t)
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
    st = pd.DataFrame(sizes); st["p_holm"] = holm(st.p); st.to_csv(TABLES / "size_tests_holm.csv", index=False, float_format=FMT)
    print(st.round(4).to_string(index=False))
    summ = pd.concat(summ); summ.to_csv(TABLES / "summary.csv", index=False, float_format=FMT)
    dms = pd.concat(dms); dms["p_holm_global"] = holm(dms.p); dms.to_csv(TABLES / "dm_tests_holm.csv", index=False, float_format=FMT)
    pd.concat(fried).to_csv(TABLES / "friedman_ranks.csv", index=False, float_format=FMT)
    if covt: pd.concat(covt).to_csv(TABLES / "covariate_tests_holm.csv", index=False, float_format=FMT)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(summ.round(3).to_string(index=False)); print(dms.round(4).to_string(index=False))
    if covt: print(pd.concat(covt).round(4).to_string(index=False))
    sens = RESULTS / "sensitivity_cross_learning_on"
    if sens.exists():  # side check: the same Chronos-3 models with cross-learning switched on
        rows = []
        for name in DATASETS:
            off = summarise(score(name)).set_index("model").mean_MASE
            on = summarise(score(name, sens)).set_index("model").mean_MASE
            for m in [m for m in off.index if m.startswith("chronos-3") and m in on.index]:
                rows.append(dict(dataset=name, model=m, MASE_cross_learning_off=off[m], MASE_cross_learning_on=on[m],
                                 pct_change_on_vs_off=(on[m] / off[m] - 1) * 100))
        sc = pd.DataFrame(rows); sc.to_csv(TABLES / "sensitivity_cross_learning.csv", index=False, float_format=FMT)
        print(sc.round(4).to_string(index=False))
    print(pd.concat(fried).groupby("dataset")[["friedman_chi2", "friedman_p"]].first())
