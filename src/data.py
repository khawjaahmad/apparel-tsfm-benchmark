"""Load processed series and define rolling-origin cutoffs (identical for every model)."""
import pandas as pd
from config import PROCESSED, DATASETS
from events import event_covariates


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / f"{name}.csv", parse_dates=["timestamp"])
    df["target"] = df["target"].astype(float)
    df = df.sort_values(["id", "timestamp"]).reset_index(drop=True)
    if name == "pakistan_ecom":
        cov = event_covariates(pd.date_range(df.timestamp.min(), df.timestamp.max(), freq="D")).reset_index()
        df = df.merge(cov, on="timestamp", how="left")
    return df


def offset(name: str, k: int):
    return pd.DateOffset(days=k) if DATASETS[name]["freq"] == "D" else pd.DateOffset(months=k)


def cutoffs(name: str, df: pd.DataFrame):
    c = DATASETS[name]; end = df.timestamp.max()
    return [end - offset(name, c["H"] + c["stride"] * i) for i in range(c["n_origins"])][::-1]


def splits(name: str, df: pd.DataFrame):
    """Yield (origin index, cutoff, context, test) for each rolling origin."""
    H = DATASETS[name]["H"]
    for i, cut in enumerate(cutoffs(name, df)):
        yield i, cut, df[df.timestamp <= cut], df[(df.timestamp > cut) & (df.timestamp <= cut + offset(name, H))]


def cross_learning() -> bool:
    """Chronos cross-learning (joint forecasting of all series of a dataset). Off by default; set
    CHRONOS_CROSS_LEARNING=1 to produce the side-check forecasts."""
    import os
    return os.environ.get("CHRONOS_CROSS_LEARNING") == "1"


def save_forecasts(rows: list, name: str, tag: str):
    """Write forecasts. With CHRONOS_CROSS_LEARNING=1 (side check) they go to results/sensitivity_cross_learning_on/."""
    from config import FORECASTS, RESULTS
    folder = RESULTS / "sensitivity_cross_learning_on" if cross_learning() else FORECASTS
    folder.mkdir(parents=True, exist_ok=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(folder / f"{name}__{tag}.csv.gz", index=False)
    return out
