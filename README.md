# Zero-shot foundation models for apparel and textile demand forecasting (Pakistan + H&M)

Code and results for an empirical comparison of zero-shot time-series foundation models against
classical statistical baselines on apparel/textile sales, with a focus on Pakistan and on
Islamic-calendar events (Eid ul Fitr, Eid ul Adha, Ramadan) as known-in-advance covariates.

## Datasets

| Key | Source | Series | Frequency | Span |
|---|---|---|---|---|
| `pakistan_ecom` | [Pakistan's Largest E-commerce Dataset](https://www.kaggle.com/datasets/zusmani/pakistans-largest-ecommerce-dataset) (Kaggle) – units sold, fulfilled orders (`complete`, `received`), fashion categories | Men's Fashion, Women's Fashion, Kids & Baby, All fashion | daily | 2016-07-01 – 2018-08-26 |
| `hm_index` | [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations), via the public parquet copy [`derrickmwiti/hm-personalized-fashion-recommendations`](https://www.kaggle.com/datasets/derrickmwiti/hm-personalized-fashion-recommendations) – units per index group (`index_group_name`) | 5 index groups | daily | 2018-09-20 – 2020-09-22 |
| `hm_product` | same – units per product group (groups with ≥300k units) | 9 product groups | daily | 2018-09-20 – 2020-09-22 |
| `pbs_monthly` | [Pakistan Bureau of Statistics](https://www.pbs.gov.pk/external-trade-statistics/) monthly export statements – US$ million | Total exports, Textile group, Knitwear, Readymade garments, Bed wear, Towels, Cotton cloth, Cotton yarn | monthly | 2022-01 – 2026-10 |

The Kaggle data are **not** redistributed here; the prepare scripts download them. A snapshot of the
processed PBS series (public government statistics) is in `data/snapshot/` because PBS file URLs change.

## Models

| Model | Hugging Face ID | Run with | Weights licence |
|---|---|---|---|
| Chronos-3 mini / small | `amazon/chronos-3-mini`, `amazon/chronos-3-small` | `chronos-forecasting` 3.0.0, CPU | Apache-2.0 |
| Chronos-3 large (1.5B²) | `amazon/chronos-3-large` | GPU forecasting service (`src/run_api.py`) | Apache-2.0 |
| Chronos-2 | `amazon/chronos-2` | `chronos-forecasting` 3.0.0, CPU | Apache-2.0 |
| TimesFM 2.5 (200M) | `google/timesfm-2.5-200m-pytorch` | `timesfm` 3.0.2, CPU | Apache-2.0 |
| TimesFM 3.0 (330M¹) | `google/timesfm-3.0-pytorch` | GPU forecasting service (`src/run_api.py`) | TimesFM Non-Commercial License v1.0 |
| Moirai 2.0 small | `Salesforce/moirai-2.0-R-small` | `uni2ts` 2.0.0, CPU | CC-BY-NC-4.0 (research only) |

¹ Google Research, "TimesFM-3: a zero-shot foundation model for multivariate forecasting" (blog); the model card
lists 0.3B. ² Size table on the `amazon/chronos-3-large` model card.

* All foundation models are zero-shot and forecast **each series on its own**: Chronos runs use
  `cross_learning=False` (Chronos-3 defaults to `True`, which forecasts all series of a dataset jointly).
  Results with cross-learning switched on are kept as a side check (`sensitivity_cross_learning.csv`).
* The two larger models were run through a self-hosted GPU service that wraps the same libraries
  (`src/run_api.py` sends the same contexts, horizons and quantiles; set `TIMESERIES_API_URL` and
  `TIMESERIES_API_KEY` to use your own service with the same interface). The settings of that run are in
  `results/api_run_info.json`.
* **Classical baselines (`statsforecast` 2.1.1):** seasonal naive, naive, window average, AutoETS, AutoARIMA, AutoTheta.
* **Event covariates (Pakistan e-commerce only):** pre-Eid rush (days −14…−4), Eid shutdown (−3…+3), Ramadan,
  November mega-sale week; passed as known future covariates to Chronos-3-small, Chronos-2, Chronos-3-large and
  TimesFM-3.0. Dates are Pakistan observance dates (`src/events.py`). Ashura (9–10 Muharram) is not modelled; the
  2017 Ashura holidays (30 Sep – 1 Oct) fall in the test period, when sales were zero.

## Evaluation design

Rolling origins (expanding window). Daily data: 26 origins, 28-day horizon, 14-day stride.
Monthly data: 25 origins, 6-month horizon, 1-month stride. Metrics: MASE (in-sample seasonal-naive scale,
m = 7 daily / 12 monthly), relative MAE vs seasonal naive (geometric mean), WQL over quantiles 0.1/0.5/0.9,
80% interval coverage (inclusive and strict bounds; they differ by up to 3 points for Chronos-3, which rounds forecasts
of integer data, and by under 0.1 point for other models). Significance: each foundation model is compared with **every** classical baseline (no baseline is
picked on the test data) by a Diebold–Mariano test on per-origin mean MASE, with Newey–West variance (Bartlett
weights, truncation at the window overlap: 1 daily, 5 monthly) and the Harvey–Leybourne–Newbold correction.
Holm adjustment within each dataset (42 tests) and across all 168 tests. A sign test on the same per-origin
differences is reported as a supplementary check; it was added after we saw that one Pakistan origin (the
November 2017 sale) dominates most of the Pakistan DM tests, and it ignores the overlap between origins, so it is anti-conservative.
Separate DM tests ask whether the larger model of a family beats the smaller one, and whether event covariates
help. Friedman test across all 13 models per dataset (origins as blocks; overlap ignored).

## Main results (mean MASE, lower is better)

Bold: lowest value per column among the models without covariates.

| Model | Pakistan e-com (daily) | H&M index groups (daily) | H&M products (daily) | PBS exports (monthly) |
|---|---|---|---|---|
| Chronos-3-mini | 0.584 | 0.688 | 0.814 | 0.774 |
| Chronos-3-small | 0.577 | 0.682 | 0.800 | 0.766 |
| Chronos-3-large | 0.586 | 0.674 | 0.795 | 0.772 |
| Chronos-2 | 0.565 | **0.662** | **0.793** | 0.805 |
| TimesFM 2.5 | 0.560 | 0.715 | 0.830 | 0.749 |
| TimesFM-3.0 | **0.558** | 0.680 | 0.808 | 0.754 |
| Moirai 2.0 small | 0.564 | 0.704 | 0.817 | 0.779 |
| Best classical | 0.775 (AutoARIMA) | 0.845 (AutoARIMA) | 0.990 (Naive) | **0.740** (Window average) |
| Seasonal naive | 0.866 | 0.983 | 1.157 | 0.758 |
| Chronos-3-small + event covariates | 0.470 | – | – | – |
| TimesFM-3.0 + event covariates | 0.445 | – | – | – |

* Metrics can rank models differently: on Pakistan, AutoARIMA has the lowest mean MASE of the classical models but
  the highest relative MAE (1.15) in figure 1. It is worse than seasonal naive in 57% of (origin, series) cases, but on
  the 10% of cases that are hardest for seasonal naive its mean MASE is 2.31 against 3.66, which pulls its average down.
* **H&M (both daily datasets):** every foundation model beats every classical baseline, by 15–47% in mean MASE
  (all 84 comparisons Holm p ≤ 0.027 within dataset; 55 of 84 also below 0.05 after correcting across all 168 tests).
* **Pakistan e-commerce:** every foundation model is 24–36% better than every classical baseline in mean MASE, but
  only 6 of 42 comparisons are significant within the dataset: those with AutoARIMA for every model except
  Chronos-3-large (Holm p = 0.008–0.041; Chronos-3-large 0.068). Three remain after global correction: TimesFM-3.0,
  Chronos-2 and TimesFM 2.5. In the comparisons with seasonal naive, naive, AutoETS and AutoTheta, one origin
  (cutoff 19 Nov 2017, covering the November sale) accounts on average for 63–87% of the variance of the loss differences. On the supplementary sign test, foundation models win in 16–26 of 26 origins and 34 of
  42 comparisons are significant (Holm).
* **PBS exports (monthly):** no foundation model is significantly better than the four strongest baselines (window
  average, seasonal naive, AutoARIMA, AutoETS). All seven beat the naive (last value) forecast by 13–19%, five of them
  significantly (not Chronos-2 or Moirai), and TimesFM 2.5 beats AutoTheta (−6.1%, Holm p = 0.047). Chronos-2 is significantly worse than the 12-month window average
  (+8.7%, Holm p = 0.032 within dataset; 0.088 across all tests).
* **Model size does not matter here.** No larger model is significantly better than its smaller sibling (12 tests,
  all Holm p ≥ 0.49; largest gain TimesFM-3.0 vs 2.5 on H&M index groups, −5.0%, raw p = 0.041).
  Chronos-3-large is within 1.6% of Chronos-3-small on every dataset (`size_tests_holm.csv`).
* **Cross-learning (side check):** switching it on makes Chronos-3 mini, small and large (without covariates) 0.6–3.2% worse on the daily datasets and
  2.8–4.3% better on PBS exports, whose series include totals of the others. To regenerate these forecasts run
  `CHRONOS_CROSS_LEARNING=1 python run_main.py` (and `run_api.py`) before `evaluate.py`.
* **Event covariates (Pakistan):** adding the four flags (pre-Eid rush, Eid shutdown, Ramadan, sale week) cuts error
  by 17–20% for each of the four models we ran with covariates, but almost all of this comes from the November sale flag, which rests on one sale in the test period;
  no covariate test is significant (Holm p = 1.0). The Eid and Ramadan flags alone change error by −0.3% to +0.3%.
  (An earlier version reported small significant Eid/Ramadan gains; they came from Chronos-3's cross-learning and
  disappear when each series is forecast on its own.)

Full tables: `results/tables/` (`summary.csv`, `dm_tests_holm.csv`, `covariate_tests_holm.csv`, `size_tests_holm.csv`, `sensitivity_cross_learning.csv`, `friedman_ranks.csv`;
`scores_per_series_origin.csv` and the raw forecasts in `results/forecasts/` are regenerated by the scripts). Figures: `results/figures/`.

![Relative MAE vs seasonal naive, all models](results/figures/fig1_relative_mae_all_models.png)

![Event covariates, Pakistan e-commerce](results/figures/fig2_event_covariates.png)

Both figures are written by `src/figures.py`.

## Reproduce

Three environments are needed because the model libraries pin incompatible dependencies
(CPU is enough for all models except the two run on the GPU service; the CPU part takes about 1 hour on 2 cores).

```bash
python3 -m venv .venv-main    && .venv-main/bin/pip install -r envs/requirements-main.txt
python3 -m venv .venv-timesfm && .venv-timesfm/bin/pip install -r envs/requirements-timesfm.txt
uv venv -p 3.11 .venv-moirai  && uv pip install -p .venv-moirai/bin/python -r envs/requirements-moirai.txt
export TIMESERIES_API_URL=... TIMESERIES_API_KEY=...   # optional: Chronos-3-large and TimesFM-3.0 (run_api.py)
bash run_all.sh
```

`run_all.sh` uses the shipped PBS snapshot, so results do not change when PBS publishes a new month; run
`prepare_pbs.py` without `--snapshot` to re-scrape. To re-score after running the models: `cd src && python evaluate.py && python figures.py`.
`prepare_pbs.py` uses `pdftotext` (poppler) when installed and falls back to `pdfplumber`; both paths were checked to
give identical series. Kaggle downloads work anonymously via `kagglehub` for these public datasets.

## Limitations

* The Pakistan e-commerce data end in 2018 and contain a single November sale, three Eid occurrences and one Ashura
  in the test period. The event windows were set by us; the sale window matches the 2016 sale (in the training
  context) and was confirmed on the 2017 sale only afterwards, so covariate results should be read as exploratory.
* The H&M test windows run from about September 2019 to September 2020, so roughly half falls during COVID-19.
  H&M product groups were selected by total volume over the whole span (≥300k units), test period included.
* The PBS series has 58 months and uses the most final figure available, not the figure known at each origin.
* Several series are totals of others in the same dataset ("All fashion", "Total exports", "Textile group").
* A few median forecasts are negative: AutoETS (16) and AutoTheta (20) on Pakistan, Chronos-2 (1) on H&M products;
  no other model produced any.
* All models are used zero-shot (no fine-tuning) on aggregate series, not individual products or stores. Results cover
  point and three-quantile accuracy only. Test windows of neighbouring origins overlap, which the DM tests account for
  and the Friedman and sign tests do not.

## Licence

Code: MIT. Data remain under their providers' terms (Kaggle dataset licences, H&M competition rules, PBS). Model weights
keep their own licences (see the Models table); TimesFM 3.0 and Moirai 2.0 are for non-commercial use only.
