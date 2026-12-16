# Day-ahead forecasting of solar, wind and load on German open grid data

A small, end-to-end forecasting project: hourly solar generation, wind generation and
electricity demand for Germany, forecast 24 hours ahead with LightGBM, backtested with
rolling-origin splits against naive baselines, with 80% prediction intervals and an
anomaly-screening pass on the same series.

The point of the project is not a big number. It is that every step is honest: the
splits never look forward, the baselines are the ones an operator already has for free,
the intervals are checked for real coverage instead of being asserted, and the one target
where the model does **not** beat the simplest baseline is reported as such, with a
diagnosis of why.

![Day-ahead MAE against baselines](results/figures/fig_mae_comparison.png)

## Data

| | |
|---|---|
| Source | Energy-Charts, Fraunhofer ISE, `https://api.energy-charts.info/v2/public_power` (country `de`) |
| Licence | CC BY 4.0, attribution `energy-charts.info`. Every API response states its licence and `scripts/download_data.py` refuses to keep a response whose licence field is not CC BY 4.0 |
| Content | Solar, wind onshore, wind offshore and load, 15-minute resolution, averaged to hourly means (MW) |
| Span in this repo | 2024-12-01 to 2026-12-15, 17,879 hours, no missing hours |
| Local copy | `data/processed/de_hourly.csv` (1.1 MB) is committed so the project runs without network access |

Germany is used because it publishes a clean, free, hourly generation series. There is no
equivalent public hourly solar and wind generation feed for Egypt, so this project does not
pretend to model the Egyptian grid. What transfers is the method.

Refresh the data with:

```bash
python scripts/download_data.py --start 2024-12-01 --end 2026-12-15
```

## Method

**Targets.** `solar`, `wind` (onshore + offshore) and `load`, in MW, forecast 1, 6 and 24
hours ahead. Each horizon gets its own model, trained only on rows whose target hour is in
the training window.

**Features** (all computed from data at or before the issue hour `t`):

- lags of the target: 1, 2, 3, 23, 24, 25, 47, 48, 49, 167, 168, 169 hours
- rolling mean and standard deviation over 6, 24 and 168 hours, plus 24-hour min and max
- calendar of the target hour in German local time: hour, weekday, month, weekend flag,
  nationwide public holidays (computed, not hardcoded), sine/cosine encodings
- sun elevation and a Haurwitz clear-sky irradiance proxy for the target hour, from the
  clock and one latitude/longitude

The last two groups describe the *target* hour and are known arbitrarily far ahead, so they
are not leakage. `tests/test_features.py` proves the rest: it rewrites every value after a
cut and asserts the feature rows before the cut do not move.

**Model.** LightGBM, 300 trees, 63 leaves, least squares for the point forecast. Deliberately
small: 15k hourly rows do not support a big model, and a reviewer can read every parameter.

**Backtest.** Six expanding-window folds, each with a 28-day test window, so the test period
covers 168 days (4,032 scored hours per target per horizon) and the last fold ends on the
last day of data. Each fold also holds out the 14 days before the test window as a
calibration window the models never fit on. Training rows are selected by *target* time, so
no training row can predict an hour that is scored.

**Baselines.** Same hour yesterday, same hour last week, and the weekday-hour average from
the training window. A forecast that cannot beat these is not worth deploying.

**Prediction intervals.** Quantile LightGBM at the 10th and 90th percentile gives a raw 80%
interval. It under-covers, so split-conformal calibration (CQR, Romano et al. 2019) widens it
by the empirical quantile of the conformity scores on the held-out calibration window, and
the result is clipped at zero because generation cannot be negative. Coverage is measured on
the test window, which the calibration never saw.

**Anomaly screening.** Physical rules (missing hour, negative generation, solar generation
while the sun is more than 5 degrees below the horizon, a sensor stuck on one value) plus a
deviation rule that compares each hour with the median of the same hour-of-week over the
previous four weeks, scaled by the recent spread rather than one spread for the whole series.
IsolationForest on the same hourly features is reported as a second opinion.

## Results

All numbers below come from `python run_backtest.py` on the committed data. Day-ahead
(24 h), mean over the six folds, 4,032 scored hours per target:

| target | LightGBM MAE (MW) | same hour yesterday | same hour last week | weekday-hour average | skill vs yesterday | WAPE |
|---|---|---|---|---|---|---|
| load | **1,533** | 3,833 | 2,258 | 4,621 | **+59.9%** | 2.9% |
| solar | 2,246 | **2,088** | 2,868 | 5,163 | **-3.9%** | 27.9% |
| wind | **7,742** | 8,216 | 13,328 | 9,053 | **+5.7%** | 47.6% |

Error against horizon (MAE in MW, skill against same hour yesterday in brackets):

| horizon | load | solar | wind |
|---|---|---|---|
| 1 h | 823 (+78.5%) | 620 (+70.2%) | 1,348 (+83.2%) |
| 6 h | 1,420 (+62.9%) | 2,111 (+0.2%) | 4,431 (+45.0%) |
| 24 h | 1,533 (+59.9%) | 2,246 (-3.9%) | 7,742 (+5.7%) |

![Error against horizon](results/figures/fig_horizon_sweep.png)

**Reading this honestly.** Load is the win: a 60% error reduction against persistence at
day-ahead, because demand is driven by calendar and habit, which the features carry. Wind
gains little at 24 hours and the gain is not stable across folds, which is what you would
expect when the driver is tomorrow's weather rather than today's. Solar loses to "same hour
yesterday" at 24 hours. That is not a bug in the code, it is the missing input: the model
knows the calendar and the sun angle, but it cannot know that tomorrow is overcast, and
persistence inherits today's sky for free. The worst fold for solar (22 September to 20
October 2026: 3,268 MW MAE against 2,386 MW for persistence) is a stretch where the model
was systematically low: September 2026 averaged 10.7 GW of solar against 8.6 GW in
September 2025, and a model trained on one previous autumn averages the two.

Intervals, 80% nominal, mean over folds:

| target | raw coverage | conformal coverage | raw width (MW) | conformal width (MW) | Winkler raw | Winkler conformal |
|---|---|---|---|---|---|---|
| load | 56.6% | 78.0% | 3,110 | 4,822 | 7,773 | **6,919** |
| solar | 65.4% | 80.4% | 3,775 | 4,672 | 10,657 | **10,352** |
| wind | 43.4% | 73.1% | 12,891 | 20,558 | 39,257 | **31,778** |

The raw quantile models under-cover badly (43% to 65% against a nominal 80%), which is the
usual outcome for a small model on a heavy-tailed series. Conformal calibration restores
coverage to within 7 points of nominal on all three, and improves the Winkler score on all
three, meaning the wider intervals pay for themselves. Wind still lands 5 points short of
80%, and the reason is visible in the fold table: the 14-day calibration window is short and
wind's distribution shifts from week to week.

![Interval coverage](results/figures/fig_interval_coverage.png)

Anomaly screening over the same 17,879 hours:

| series | rule flags | IsolationForest flags | agreement |
|---|---|---|---|
| solar | 492 | 88 | 27 |
| wind | 24 | 88 | 2 |
| load | 180 | 88 | 54 |

The public series is already quality controlled, so the flags are few, and reading them is
more useful than counting them:

- **Load, 180 hours:** almost all of it is 24 and 25 December, when demand collapses against
a weekday-hour expectation. The detector is right that the hours are unusual and wrong about
the cause: it has no holiday calendar, so Christmas looks like an anomaly instead of a known
pattern. Adding holidays to the expectation is the fix.
- **Wind, 24 hours:** one storm on 15 September 2025, where output ran at 38.9 GW against a
four-week expectation of 8.0 GW. A real event, correctly flagged.
- **Solar, 492 hours:** 30 hours of reported output while the sun was more than 5 degrees
below the horizon, all between 268 MW and 1,149 MW, which is 0.5% to 2% of peak. That is
twilight spillover in the published estimate rather than a fault, and exactly the kind of
thing a plant-level check would want to see. The other 462 hours are far from the four-week
expectation and cluster in February to April, when a four-week-old median is a poor
expectation because the days are lengthening fast. That is the known weakness of the rule,
and it is why the relative-deviation condition exists at all.

The two detectors agree little (27 hours out of 492 and 88 on solar), which is itself the
useful finding: IsolationForest flags "unusual" without a reason, and on this data the
reasons matter more than the flag.

![Anomaly screening, solar](results/figures/fig_anomalies_solar.png)

## Limitations

- **No numerical weather prediction input.** This is the biggest one. Operational solar and
  wind forecasting is driven by an NWP feed (cloud cover, irradiance, wind speed at hub
  height). Without it, day-ahead solar cannot beat persistence, as the results show. The
  weather archive I could reach for free stitches each model run's first hours into a
  continuous series, which would quietly hand the model a nowcast and inflate the skill, so
  I left it out rather than publish a number I could not defend.
- **Installed capacity grows during the test period** (German solar capacity went from about
  108 GW at the end of 2024 to about 123 GW at the end of 2025), and a level model cannot
  extrapolate that. Normalising by installed capacity, or forecasting the clear-sky index and
  scaling back, is the right fix. I measured a clear-sky-index variant at +1.6% skill against
  persistence instead of -3.9%, but it needs an interpolated capacity series, so it is not in
  this version.
- **Six folds is a small sample.** Per-fold results are in `results/metrics_by_fold.csv` and
  the spread across folds is larger than the difference between some models.
- **One country, one climate.** Nothing here has been tested on Egyptian data.
- **Anomaly labels do not exist** for this data, so the detector is not scored for precision
  or recall. It reports what it flagged, not what it got right.

## Repository layout

```
scripts/download_data.py     fetch the raw 15-minute series and build the hourly file
src/energy_forecast/
    data.py                  load and validate the hourly series
    features.py              lags, rolling statistics, calendar, holidays, sun position
    baselines.py             the three naive baselines
    models.py                LightGBM point and quantile models, conformal calibration
    backtest.py              rolling-origin folds and their masks
    metrics.py               MAE, RMSE, WAPE, skill score, interval coverage, Winkler score
    anomaly.py               rule-based and IsolationForest screening
run_backtest.py              the whole backtest, writes results/ and figures
run_anomaly.py               the anomaly pass, writes results/anomalies.csv and a figure
tests/                       leakage, split, metric and conformal tests
results/                     metrics, predictions, figures (regenerated by the scripts)
```

## How to run

```bash
python -m pip install -r requirements.txt

python scripts/download_data.py     # optional, the processed CSV is committed
python run_backtest.py              # about 2 minutes on one CPU core
python run_anomaly.py               # about 5 seconds
python -m pytest                    # 30 tests
```

`run_backtest.py --targets solar --horizons 24 --folds 2` runs a fast subset while iterating.

## Attribution

Electricity data: Energy-Charts.info, Fraunhofer ISE, CC BY 4.0. Code: MIT.
