# Zero-shot foundation models for apparel and textile demand forecasting (Pakistan + H&M)

Code and results for an empirical comparison of zero-shot time-series foundation models against
classical statistical baselines on apparel/textile sales, with a focus on Pakistan and on
Islamic-calendar events (Eid ul Fitr, Eid ul Adha, Ramadan) as known-in-advance covariates.

## Datasets

| Key | Source | Series | Frequency | Span |
|---|---|---|---|---|
| `pakistan_ecom` | [Pakistan's Largest E-commerce Dataset](https://www.kaggle.com/datasets/zusmani/pakistans-largest-ecommerce-dataset) (Kaggle) – units sold, fulfilled orders (`complete`, `received`), fashion categories | Men's Fashion, Women's Fashion, Kids & Baby, All fashion | daily | 2016-07-01 – 2018-08-26 |
| `hm_index` | [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations), via the public parquet copy [`derrickmwiti/hm-personalized-fashion-recommendations`](https://www.kaggle.com/datasets/derrickmwiti/hm-personalized-fashion-recommendations) – units per department | 5 index groups | daily | 2018-09-20 – 2020-09-22 |
| `hm_product` | same – units per product group (groups with ≥300k units) | 9 product groups | daily | 2018-09-20 – 2020-09-22 |
| `pbs_monthly` | [Pakistan Bureau of Statistics](https://www.pbs.gov.pk/external-trade-statistics/) monthly export statements – US$ million | Total exports, Textile group, Knitwear, Readymade garments, Bed wear, Towels, Cotton cloth, Cotton yarn | monthly | 2022-01 – 2026-10 |

The Kaggle data are **not** redistributed here; the prepare scripts download them. A snapshot of the
processed PBS series (public government statistics) is in `data/snapshot/` because PBS file URLs change.

## Models

* **Zero-shot foundation models:** Chronos-3 small and mini, Chronos-2 (`chronos-forecasting` 3.0.0),
  TimesFM 2.5 200M (`timesfm` 3.0.2), Moirai 2.0 small (`uni2ts` 2.0.0), and two larger models:
  Chronos-3-large (1.5B) and TimesFM-3.0 (330M). The two larger models were run on a GPU through a self-hosted
  forecasting service (`src/run_api.py`, which sends the same contexts and horizons; set `TIMESERIES_API_URL` and
  `TIMESERIES_API_KEY` to use your own service with the same interface). TimesFM-3.0 weights are licensed for
  non-commercial use only.
* **Classical baselines (`statsforecast` 2.1.1):** seasonal naive, naive, window average, AutoETS, AutoARIMA, AutoTheta.
* **Event covariates (Pakistan e-commerce only):** pre-Eid rush (days −14…−4), Eid shutdown (−3…+3), Ramadan,
  November mega-sale week; passed as known future covariates to Chronos-3-small, Chronos-2, Chronos-3-large and TimesFM-3.0. Dates are Pakistan observance dates
  (see `src/events.py`). Check each model card for its weights' licence before reuse.

## Evaluation design

Rolling origins (expanding window). Daily data: 26 origins, 28-day horizon, 14-day stride.
Monthly data: 25 origins, 6-month horizon, 1-month stride. Metrics: MASE (in-sample seasonal-naive scale,
m = 7 daily / 12 monthly), relative MAE vs seasonal naive (geometric mean), WQL over quantiles 0.1/0.5/0.9,
80% interval coverage. Significance: Diebold–Mariano tests on per-origin mean MASE with Newey–West variance
(lag = window overlap) and the Harvey–Leybourne–Newbold correction; Holm adjustment within each dataset and
across all comparisons; Friedman test across all 13 models per dataset. A separate test asks whether the
larger model of a family beats the smaller one (Chronos-3 large vs small, small vs mini; TimesFM 3.0 vs 2.5).

## Main results (mean MASE, lower is better)

| Model | Pakistan e-com (daily) | H&M departments (daily) | H&M products (daily) | PBS exports (monthly) |
|---|---|---|---|---|
| Chronos-3-small | 0.594 | 0.698 | 0.811 | 0.744 |
| Chronos-3-mini | 0.591 | 0.696 | 0.820 | 0.751 |
| Chronos-2 | 0.565 | **0.662** | **0.793** | 0.805 |
| TimesFM 2.5 | 0.560 | 0.715 | 0.830 | 0.749 |
| Moirai 2.0 small | 0.564 | 0.704 | 0.817 | 0.779 |
| Chronos-3-large | 0.590 | 0.695 | 0.803 | **0.739** |
| TimesFM-3.0 | **0.558** | 0.680 | 0.808 | 0.754 |
| Best classical | 0.775 (AutoARIMA) | 0.845 (AutoARIMA) | 0.990 (Naive) | 0.740 (Window average) |
| Seasonal naive | 0.866 | 0.983 | 1.157 | 0.758 |
| Chronos-3-small + event covariates | 0.471 | – | – | – |
| TimesFM-3.0 + event covariates | **0.445** | – | – | – |

* On all three **daily** datasets every foundation model beats the best classical baseline by 15–28%
  (Holm-adjusted p ≤ 0.019 within dataset; across all 56 comparisons p ≤ 0.044 except Chronos-3-small, 0.052,
  and Chronos-3-large, 0.083, on Pakistan e-commerce).
* On the **monthly** PBS series no foundation model differs significantly from the best baseline
  (Holm p = 1.0); Chronos-2 is significantly worse than the 12-month window average (Holm p = 0.005).
* **Model size does not matter here.** No larger model is significantly better than its smaller sibling on any
  dataset (12 tests, all Holm p ≥ 0.5; largest gain TimesFM-3.0 vs 2.5 on H&M departments, −5.0%, raw p = 0.042).
  Chronos-3-large (1.5B) is within about 1% of Chronos-3-small on every dataset (`size_tests_holm.csv`).
* **Event covariates (Pakistan):** adding all four flags cuts error by 17–21% for every model that accepts covariates,
  but most of this comes from the November sale flag, which rests on one sale event in the test period (Holm p = 1.0).
  Eid/Ramadan flags alone give small, consistent gains for Chronos-3-small (−1.0% to −1.8%, better in 20–21 of 26
  origins; raw p = 0.006–0.013, Holm p = 0.059–0.092 across the 10 covariate tests).

Full tables: `results/tables/` (`summary.csv`, `dm_tests_holm.csv`, `covariate_tests_holm.csv`, `size_tests_holm.csv`, `friedman_ranks.csv`;
`scores_per_series_origin.csv` and the raw forecasts in `results/forecasts/` are regenerated by the scripts). Figures: `results/figures/`.

![Relative MAE vs seasonal naive, all models](results/figures/fig1_relative_mae_all_models.png)

![Event covariates, Pakistan e-commerce](results/figures/fig2_event_covariates.png)

Both figures are written by `src/figures.py`.

## Reproduce

Three environments are needed because the model libraries pin incompatible dependencies
(CPU is enough; the full run takes about 1 hour on 2 CPU cores).

```bash
python3 -m venv .venv-main    && .venv-main/bin/pip install -r envs/requirements-main.txt
python3 -m venv .venv-timesfm && .venv-timesfm/bin/pip install -r envs/requirements-timesfm.txt
uv venv -p 3.11 .venv-moirai  && uv pip install -p .venv-moirai/bin/python -r envs/requirements-moirai.txt
export TIMESERIES_API_URL=... TIMESERIES_API_KEY=...   # optional: Chronos-3-large and TimesFM-3.0 (run_api.py)
bash run_all.sh
```

To re-score after running the models: `cd src && python evaluate.py && python figures.py`.
`prepare_pbs.py` uses `pdftotext` (poppler) when installed and falls back to `pdfplumber`; both paths were checked to
give identical series. Kaggle downloads work anonymously via `kagglehub` for these public datasets.

## Limitations

The Pakistan e-commerce data end in 2018 and contain a single November sale and three Eid occurrences in the test period;
the H&M test period falls during COVID-19 (2019–2020); the PBS series has 58 months, mixing provisional and revised
figures (the most final figure available is used). Results cover point and three-quantile accuracy only. All models are used zero-shot (no fine-tuning), and the
series are aggregates (category or department totals), not individual products or stores.

## Licence

Code: MIT. Data remain under their providers' terms (Kaggle dataset licences, H&M competition rules, PBS).
