"""TimesFM 2.5 (200M, PyTorch) zero-shot. Run in the env from envs/requirements-timesfm.txt."""
import sys, time, numpy as np, pandas as pd, torch, timesfm
from config import DATASETS
import data

torch.set_float32_matmul_precision("high")
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
model.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=128, normalize_inputs=True,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=True, fix_quantile_crossing=True))
# quantile output layout: index 0 = mean, 1..9 = quantiles 0.1..0.9
QI = {"q0.1": 1, "q0.5": 5, "q0.9": 9}
for name in sys.argv[1:] or list(DATASETS):
    c = DATASETS[name]; df = data.load(name); rows, t0 = [], time.time()
    freq = "D" if c["freq"] == "D" else "MS"
    for i, cut, ctx, test in data.splits(name, df):
        ids = sorted(ctx.id.unique())
        series = [ctx[ctx.id == s].sort_values("timestamp").target.to_numpy(dtype=np.float32) for s in ids]
        _, q = model.forecast(horizon=c["H"], inputs=series)
        for j, s in enumerate(ids):
            ts = pd.date_range(cut + data.offset(name, 1), periods=c["H"], freq=freq)
            rows.append(pd.DataFrame({"id": s, "timestamp": ts, **{k: q[j, :c["H"], v] for k, v in QI.items()}})
                        .assign(dataset=name, model="timesfm-2.5", origin=i, cutoff=cut))
        print(f"timesfm {name} origin {i + 1}/{c['n_origins']} ({time.time() - t0:.0f}s)", flush=True)
    data.save_forecasts(rows, name, "timesfm")
