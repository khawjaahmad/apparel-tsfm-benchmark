"""Moirai 2.0 (small) zero-shot. Run in the Python 3.11 env from envs/requirements-moirai.txt."""
import sys, time, numpy as np, pandas as pd, torch
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
from config import DATASETS
import data

module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
levels = list(np.round(module.quantile_levels, 3))
QI = {"q0.1": levels.index(0.1), "q0.5": levels.index(0.5), "q0.9": levels.index(0.9)}
for name in sys.argv[1:] or list(DATASETS):
    c = DATASETS[name]; df = data.load(name); rows, t0 = [], time.time()
    freq = "D" if c["freq"] == "D" else "MS"
    for i, cut, ctx, test in data.splits(name, df):
        ids = sorted(ctx.id.unique())
        series = [ctx[ctx.id == s].sort_values("timestamp").target.to_numpy(dtype=np.float32)[:, None] for s in ids]
        model = Moirai2Forecast(module=module, prediction_length=c["H"], context_length=min(1680, max(len(x) for x in series)),
                                target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        with torch.no_grad():
            q = np.asarray(model.predict(series))  # (batch, num_quantiles, horizon)
        for j, s in enumerate(ids):
            ts = pd.date_range(cut + data.offset(name, 1), periods=c["H"], freq=freq)
            rows.append(pd.DataFrame({"id": s, "timestamp": ts, **{k: q[j, v, :c["H"]] for k, v in QI.items()}})
                        .assign(dataset=name, model="moirai-2.0-small", origin=i, cutoff=cut))
        print(f"moirai {name} origin {i + 1}/{c['n_origins']} ({time.time() - t0:.0f}s)", flush=True)
    data.save_forecasts(rows, name, "moirai")
