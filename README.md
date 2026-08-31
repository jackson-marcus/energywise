<div align="center">

<img src="docs/brand/banner.svg" alt="EnergyWise — Building Energy Analytics & Smart Grid Intelligence" width="720">

</div>

# EnergyWise — Building Energy Analytics & Smart Grid Intelligence

**Turn raw building meter telemetry into weather-normalized baselines, anomaly alerts, priced savings actions — and then prove whether the savings actually happened.** EnergyWise forecasts each building's hourly load from weather and calendar signals, flags sustained excursions against that forecast, measures always-on baseload, and ranks efficiency recommendations by estimated annual dollar savings. It then closes the loop: an IPMVP Option C **measurement & verification** pipeline re-measures a building after a change and reports avoided energy with an interval honest enough to say *we cannot tell yet*. Alongside these, it ships a self-contained **Lambda Architecture** library reconciling slow historical baselines with sub-second streaming anomaly detection.

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

---

## The problem

A building's electricity bill hides two very different questions. *Is this month's usage normal for this weather?* is a slow, statistical question — you need months of history and a model of how load responds to temperature. *Is that chiller stuck at full draw right now?* is a fast question — you need to catch the excursion within seconds, before it runs up a peak-demand surcharge. A single system optimised for one answers the other badly: a deep historical regression is too slow to alert, and a real-time trigger has no memory of what "normal for December" means.

EnergyWise separates these concerns. An offline analytics pipeline builds weather-normalized baselines, finds waste, and prices fixes. A streaming layer watches live telemetry against those baselines and grades excursions in real time.

## What it does

- **Weather-normalized load forecast** — per building, a gradient-boosted model predicts hourly load from temperature and calendar features, so "high usage" is judged against *expected* usage for the conditions.
- **Anomaly detection** — sustained deviations from the forecast (not one-off spikes) are surfaced as excursion events with their excess kWh.
- **Baseload analysis** — night and weekend percentiles reveal always-on "phantom" draw and how large it is relative to occupied load.
- **Priced recommendations** — actionable items (night baseload audit, weekend HVAC setback) ranked by estimated annual dollar savings, with the savings assumption stated inline.
- **Measurement & verification** — given a changepoint, fit the pre-change baseline, predict the counterfactual under the reporting period's actual weather, and report avoided energy *with* the interval around it. The pipeline refuses to produce a savings figure when the data cannot support one, tells you the smallest saving the measurement could ever prove, and — for a recommendation too small to resolve yet — how many more days of metering it would take.
- **Lambda Architecture library** — an importable Batch + Speed + Serving stack that merges precomputed historical baselines with a live EWMA/z-score stream into a single graded view.

## How it works

Three subsystems live in this repo, all reachable from the API. The **analytics pipeline** (`models.analyze`) runs offline and its results are served. The **`lambda_arch` package** reconciles a historical baseline with a live stream and backs the `realtime` block of `/building/{id}`. The **M&V pipeline** (`pipeline/`) runs on demand behind `/building/{id}/verify` and is the only part that answers *did the change work*.

### Analytics pipeline (the served product)

```mermaid
flowchart LR
    Gen["make_meters.py<br/>synthetic portfolio"] --> P[("meters.parquet")]
    P --> An["models.analyze<br/>forecast · anomalies · baseload · recommend"]
    An --> J[("analysis.json")]
    An --> ML["MLflow run<br/>(metrics + params)"]
    J --> API["FastAPI (main:app)<br/>/portfolio · /building · /health"]
    P --> API
    API --> UI["Streamlit dashboard<br/>leaderboard + drill-down"]
```

`models.analyze` trains one model per building, writes a per-building `analysis.json`, and logs run metrics to MLflow. The API reads that JSON plus the raw meter series; the Streamlit UI is a thin client over the API.

### Measurement & verification (does the saving exist?)

A recommendation is a promise. In the bundled synthetic run, `analysis.json` prices building 11's night-baseload audit at $3,702 a year — 24,683 kWh, on the stated assumption that a quarter of the always-on draw is avoidable. Once somebody has done the work, the only question that matters is whether the meter agrees, and that question has three possible answers, not two: *yes*, *no*, and *this measurement cannot tell*. `/building/{id}/verify` returns the verdict, never a bare figure.

`GET /building/11/verify?reporting_days=60` on the synthetic portfolio — where no retrofit was ever actually applied — reports avoided energy of −0.1 kWh against a ±2,255 kWh envelope, i.e. `indistinguishable_from_noise`, and puts the smallest saving that window could ever have proved at 3.35% of consumption. It also notes that a claim as large as building 11's needs only 2.8 days of metering to become resolvable, so the silence here is a real *no*, not a *not yet*. Shrink the claim to $600/yr and the same call answers *not yet* instead, with a required duration long enough to mean "sub-meter it, don't wait".

```mermaid
flowchart LR
    In["meter history<br/>+ changepoint hour"] --> Ing[ingest<br/>split pre / post]
    Ing --> Feat[features<br/>degree-days, calendar]
    Feat --> Val{{"validate<br/>enough history? enough post?<br/>weather inside the envelope?"}}
    Val -- refuses --> Stop["not_verifiable<br/>train / evaluate / register skipped"]
    Val --> Tr[train<br/>baseline model + blocked backtest]
    Tr --> Ev{{"evaluate<br/>ASHRAE G14 fit gate,<br/>counterfactual, interval"}}
    Ev -- refuses --> Stop
    Ev --> Reg[register<br/>reconcile against the claim]
    Reg --> Out["verdict + avoided kWh &#177; interval<br/>+ days still needed"]
```

Two of the six stages are gates. When one refuses, everything transitively downstream of it is *skipped*, not run — so a report can never contain a savings figure computed on data an earlier stage declared unusable. `validate` sits after `features` on purpose: the check that matters most is expressed in degree-day terms, so the features have to exist before it can be asked.

### Lambda Architecture library

```mermaid
flowchart TD
    Raw["Meter & weather telemetry"] --> BatchPipe["Historical log"]
    Raw --> SpeedPipe["Live event stream"]

    subgraph Batch["Batch Layer (exhaustive, slow)"]
        BatchPipe --> BP["BatchLayerProcessor"]
        BP --> BV["BatchView<br/>hourly baseline profile,<br/>night/weekend P10 baseload"]
    end

    subgraph Speed["Speed Layer (transient, fast)"]
        SpeedPipe --> SP["SpeedLayerProcessor"]
        SP --> SV["SpeedView<br/>EWMA tracker, live z-score"]
    end

    subgraph Serving["Serving Layer (unified query)"]
        BV --> SL["ServingLayer.query_building_state"]
        SV --> SL
        SL --> MV["MergedEnergyView<br/>deviation %, severity, recommendation"]
    end
```

- **Batch layer** (`BatchLayerProcessor`) — computes an immutable `BatchView` over full history: the mean load per hour-of-day, plus night and weekend 10th-percentile baseloads. High-latency, exhaustive.
- **Speed layer** (`SpeedLayerProcessor`) — maintains a per-building rolling window and EWMA tracker, scoring each incoming reading for an instantaneous excursion. Low-latency, transient.
- **Serving layer** (`ServingLayer`) — merges the two into a `MergedEnergyView`: reconciled load deviation, a severity grade, and a plain-language recommendation.

## Methodology

### Forecasting & anomalies (`models/analyze.py`)

Hourly load is modelled with a LightGBM regressor over weather and calendar features. Temperature is decomposed into heating and cooling degree hours:

$$\text{HDD}_t = \max(0,\ 15 - T_t), \qquad \text{CDD}_t = \max(0,\ T_t - 22)$$

$$\hat{L}(t) = \text{LGBM}\big(T_t,\ \text{HDD}_t,\ \text{CDD}_t,\ \text{hour}(t),\ \text{dow}(t),\ \mathbb{1}_{\text{weekend}}(t)\big)$$

The model trains on all but the final `test_days` and is evaluated on the held-out tail. Anomalies are **sustained** forecast residuals: with $\sigma$ the residual standard deviation, a run of hours where $z_t = (L_t - \hat{L}_t)/\sigma$ exceeds `z_threshold` for at least `min_run_hours` becomes one excursion event, tagged with its cumulative excess kWh.

Baseload uses percentile logic rather than a model: night draw (early-morning hours) as a fraction of occupied-hour draw exposes always-on waste. Recommendations convert avoidable kWh to dollars at the configured electricity price, with the avoidable fraction stated in each recommendation's text.

### Streaming reconciliation (`lambda_arch/`)

The speed layer tracks an exponentially weighted mean and scores each reading against the prior window's spread:

$$\mu_k = \alpha L_k + (1-\alpha)\mu_{k-1}, \quad \alpha = 0.2$$

$$z_k = \frac{L_k - \mu_{k-1}}{\sigma_{\text{window}}}, \qquad \text{live anomaly if } z_k > 2.0$$

The serving layer compares the live load to the batch baseline for the queried hour:

$$\Delta L = L_{\text{live}} - \hat{L}_{\text{batch}}, \qquad \text{Deviation} = \frac{\Delta L}{\hat{L}_{\text{batch}}}$$

- **Critical** — live anomaly *or* deviation > +40% → immediate HVAC/chiller setback recommendation.
- **Warning** — deviation > +20% → inspect sub-metered lighting and equipment.
- **Normal** — otherwise.

## Getting started

```bash
make install                 # uv sync --group dev
make test                    # uv run pytest --cov
```

Generate synthetic data and run the analysis before starting the API (the API serves precomputed results):

```bash
uv run python scripts/make_meters.py       # -> data/processed/meters.parquet
uv run python -m energywise.models.analyze  # -> data/artifacts/analysis.json (+ MLflow run)
```

Then launch the services:

```bash
make api                     # FastAPI on http://localhost:8170
make ui                      # Streamlit dashboard on http://localhost:8671
make mlflow                  # MLflow UI on http://localhost:5018
```

Or with Docker:

```bash
make docker-up               # docker compose up --build -d  (api :8170, ui :8671)
make docker-down
```

M&V also runs from the command line, without the service:

```bash
uv run energywise plan                              # stage order, with the gates marked
uv run energywise verify --building 11 --reporting-days 60
```

### Use the Lambda Architecture directly

```python
import pandas as pd
from energywise.lambda_arch import (
    BatchLayerProcessor,
    SpeedLayerProcessor,
    ServingLayer,
    StreamTelemetryRecord,
)

# 1. Batch layer: compute the immutable historical baseline
batch = BatchLayerProcessor()
history = pd.read_parquet("data/processed/meters.parquet")
batch.compute_building_batch_view(1, history)

# 2. Speed layer: ingest a live reading
speed = SpeedLayerProcessor(window_size=24, z_threshold=2.0)
speed.ingest_event(
    StreamTelemetryRecord(
        building_id=1, timestamp="2026-01-15T14:00:00Z", hour=14,
        load_kwh=145.2, temp_c=28.5, day_of_week=3, hour_of_day=14,
    )
)

# 3. Serving layer: unified graded query
serving = ServingLayer(batch_layer=batch, speed_layer=speed)
print(serving.query_building_state(1, current_hour_of_day=14).as_dict())
```

Illustrative response shape on synthetic data (values depend on your generated dataset — this is not a benchmark):

```jsonc
{
  "building_id": 1,
  "batch_baseline_kwh": 95.4,
  "realtime_load_kwh": 145.2,
  "load_deviation_kwh": 49.8,
  "deviation_pct": 0.522,
  "is_anomaly": true,
  "severity": "CRITICAL",
  "recommendation": "Immediate HVAC/chiller setback recommended: ..."
}
```

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/portfolio` | Per-building leaderboard: forecast MAPE, anomaly count, baseload ratio, estimated annual savings (sorted by savings) |
| `GET` | `/building/{building_id}` | Full analysis for one building, a tail of the raw load/temperature series, and a `realtime` block from the Lambda serving layer |
| `GET` | `/building/{building_id}/verify` | Run M&V for a changepoint (`?reporting_days=` or `?changepoint_hour=`): verdict, avoided kWh with its interval, per-stage status, and reconciliation against the claim in `analysis.json` |

The analytics endpoints return `503` until `models.analyze` has produced `analysis.json`.

## Evaluation

Evaluation runs on **synthetic** portfolio data (`scripts/make_meters.py`) that plants known inefficiencies — night waste, weekend HVAC left on — and injected anomaly windows, so there is a ground truth to check against. Running `models.analyze`:

- holds out the last `test_days` per building and reports forecast **MAPE** on that window (each building's value appears in `analysis.json` and the `/portfolio` response);
- logs `mean_mape`, `total_anomaly_events`, and `total_est_annual_usd` as MLflow metrics for the run;
- the test suite asserts the forecast beats a naive baseline and that planted anomalies are recovered — the *properties*, not fixed numbers.

To reproduce:

```bash
uv run python scripts/make_meters.py
uv run python -m energywise.models.analyze
make mlflow          # inspect the logged run at http://localhost:5018
```

Forecast numbers are intentionally omitted here: they depend entirely on the generated dataset and seed. Run the pipeline to produce them for your configuration.

### Is the savings interval honest?

An M&V pipeline that certifies savings on a building nobody touched is worse than none, so the interval is tested against a placebo: place a changepoint where nothing happened and no planted anomaly falls in the reporting window, so the true saving is exactly zero. A 90% envelope should call a change about 10% of the time.

```bash
uv run python scripts/make_meters.py                                   # seed 42, 12 buildings, 365 days
uv run python scripts/mnv_power.py --only placebo                      # measured interval
uv run python scripts/mnv_power.py --only placebo --basis closed_form  # rmse * sqrt(m)
uv run python scripts/mnv_power.py --only intervals                    # width ratio + growth exponent
uv run python scripts/mnv_power.py --only estimator                    # estimator vs a known exponent
```

False-call rate on clean placebo windows, against a nominal 10%:

| Reporting days | Measured growth law | Closed form `rmse·√m` |
|---|---|---|
| 14 | 0.128 | 0.255 |
| 30 | 0.227 | 0.318 |
| 60 | 0.265 | 0.353 |

The closed form assumes the baseline model's hourly errors are independent and average out over the window. They are not — a baseline model *drifts*, and the drift accumulates rather than cancelling. Fitting the growth law instead of assuming it puts the honest interval at a median 2.0x the closed form over 14 days, 3.0x over 30 and 6.1x over 60, with fitted exponents of 0.47–0.96 against the 0.5 that independence would imply. The estimator itself is checked against a case with a known answer: on independent noise, whose exponent is exactly 0.5, the RMS scale recovers 0.500 (an empirical 95th-percentile scale gives 0.468, biased low because long windows inside a finite residual block yield too few independent sums).

Neither interval is perfectly calibrated on this data, and the table says so. The claim is only that the measured one is wrong by less, in the direction that matters.

## Testing

```bash
make test            # uv run pytest --cov
```

- `test_lambda_architecture.py` — Batch/Speed/Serving processors and merged views
- `test_analyze.py` — forecast quality vs. naive, anomaly recovery, baseload and recommendation logic
- `test_api.py` — FastAPI endpoint contract tests
- `test_mnv_pipeline.py` — the M&V gates (that they stop work, not just report), the savings arithmetic against a planted cut, the placebo property, and the growth-law estimator against known exponents

## Limitations

- All bundled data is synthetic; feature choices, thresholds, and price assumptions would need recalibration on real meter distributions.
- The batch-layer baseline (mean hour-of-day profile + percentiles) is deliberately simple and, unlike the analytics forecast, does not weather-normalize.
- Anomaly detection is threshold-based (residual and EWMA z-scores) — sensitive to the configured thresholds and window size.
- The M&V interval is better calibrated than the closed form but is still not exact: on the placebo experiment it over-calls by roughly 1.3–2.7x the nominal 10%, growing with window length. Treat a marginal `verified_savings` as marginal.
- `days_required_to_verify_claim` inverts a fitted power law, so it is very sensitive to the fitted exponent — near `b = 0.8` the required duration for a claim just under the resolvable threshold runs to decades. That is the honest reading (whole-building metering will not settle it; sub-meter instead), but the figure itself should not be quoted as a schedule.
- M&V is whole-building Option C only. There is no Option A/B sub-metered path, no non-routine-adjustment handling, and the changepoint is supplied by the caller rather than detected.

## Project structure

```
src/energywise/
├── lambda_arch/    # Batch + Speed + Serving layers and view types (the streaming pattern)
├── models/         # analyze.py: LightGBM forecast, anomalies, baseload, recommendations
├── pipeline/       # IPMVP Option C measurement & verification
│   ├── dag.py          # stage graph; `descendants` is what lets a gate halt the run
│   ├── executor.py     # SavingsVerifier: runs the stages, skips past a refusal
│   ├── uncertainty.py  # measured error-growth law behind the savings interval
│   └── steps/          # ingest, features, validate*, train, evaluate*, register  (* = gate)
├── api/            # FastAPI app (main:app) and routes
├── ui/             # Streamlit dashboard (thin client over the API)
├── cli.py          # `energywise plan` / `energywise verify --building N`
└── settings.py     # env + configs/config.yaml loader
scripts/
├── make_meters.py  # synthetic smart-meter portfolio generator
└── mnv_power.py    # placebo, power, interval-width and estimator experiments for M&V
```

## License

MIT

---

<div align="center">

**Jackson Marcus** · Senior AI & Machine Learning Engineer

[![GitHub](https://img.shields.io/badge/GitHub-jackson--marcus-181717?logo=github&logoColor=white)](https://github.com/jackson-marcus)
[![Email](https://img.shields.io/badge/Email-contact-D14836?logo=gmail&logoColor=white)](mailto:wajahatanees41@gmail.com)

</div>
