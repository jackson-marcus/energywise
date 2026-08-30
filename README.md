<div align="center">

<img src="docs/brand/banner.svg" alt="EnergyWise — Building Energy Analytics & Smart Grid Intelligence" width="720">

</div>

# EnergyWise — Building Energy Analytics & Smart Grid Intelligence

**Turn raw building meter telemetry into weather-normalized baselines, anomaly alerts, and priced savings actions.** EnergyWise forecasts each building's hourly load from weather and calendar signals, flags sustained excursions against that forecast, measures always-on baseload, and ranks concrete efficiency recommendations by estimated annual dollar savings. Alongside the served analytics, it ships a self-contained **Lambda Architecture** library that reconciles slow, exhaustive historical baselines with sub-second streaming anomaly detection.

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

> **Portfolio project.** Built to demonstrate energy analytics, forecasting, and the Lambda Architecture pattern on synthetic smart-meter data. Not hardened for production use.

---

## The problem

A building's electricity bill hides two very different questions. *Is this month's usage normal for this weather?* is a slow, statistical question — you need months of history and a model of how load responds to temperature. *Is that chiller stuck at full draw right now?* is a fast question — you need to catch the excursion within seconds, before it runs up a peak-demand surcharge. A single system optimised for one answers the other badly: a deep historical regression is too slow to alert, and a real-time trigger has no memory of what "normal for December" means.

EnergyWise separates these concerns. An offline analytics pipeline builds weather-normalized baselines, finds waste, and prices fixes. A streaming layer watches live telemetry against those baselines and grades excursions in real time.

## What it does

- **Weather-normalized load forecast** — per building, a gradient-boosted model predicts hourly load from temperature and calendar features, so "high usage" is judged against *expected* usage for the conditions.
- **Anomaly detection** — sustained deviations from the forecast (not one-off spikes) are surfaced as excursion events with their excess kWh.
- **Baseload analysis** — night and weekend percentiles reveal always-on "phantom" draw and how large it is relative to occupied load.
- **Priced recommendations** — actionable items (night baseload audit, weekend HVAC setback) ranked by estimated annual dollar savings, with the savings assumption stated inline.
- **Lambda Architecture library** — an importable Batch + Speed + Serving stack that merges precomputed historical baselines with a live EWMA/z-score stream into a single graded view.

## How it works

Two subsystems live in this repo. The **served product** (FastAPI + Streamlit) runs the offline analytics pipeline. The **`lambda_arch` package** is a self-contained streaming library demonstrating the Batch/Speed/Serving reconciliation pattern; it is importable and tested independently of the API.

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
| `GET` | `/building/{building_id}` | Full analysis for one building plus a tail of the raw load/temperature series |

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

Numbers are intentionally omitted here: they depend entirely on the generated dataset and seed. Run the pipeline to produce them for your configuration.

## Testing

```bash
make test            # uv run pytest --cov
```

- `test_lambda_architecture.py` — Batch/Speed/Serving processors and merged views
- `test_analyze.py` — forecast quality vs. naive, anomaly recovery, baseload and recommendation logic
- `test_api.py` — FastAPI endpoint contract tests

## Limitations

- All bundled data is synthetic; feature choices, thresholds, and price assumptions would need recalibration on real meter distributions.
- The batch-layer baseline (mean hour-of-day profile + percentiles) is deliberately simple and, unlike the analytics forecast, does not weather-normalize.
- The served API exposes only the offline analytics pipeline; the `lambda_arch` streaming library is not yet wired behind an HTTP endpoint.
- Anomaly detection is threshold-based (residual and EWMA z-scores) — sensitive to the configured thresholds and window size.

## Project structure

```
src/energywise/
├── lambda_arch/    # Batch + Speed + Serving layers and view types (the streaming pattern)
├── models/         # analyze.py: LightGBM forecast, anomalies, baseload, recommendations
├── api/            # FastAPI app (main:app) and routes
├── ui/             # Streamlit dashboard (thin client over the API)
└── settings.py     # env + configs/config.yaml loader
scripts/
└── make_meters.py  # synthetic smart-meter portfolio generator
```

## License

MIT

---

<div align="center">

**Jackson Marcus** · Senior AI & Machine Learning Engineer

[![GitHub](https://img.shields.io/badge/GitHub-jackson--marcus-181717?logo=github&logoColor=white)](https://github.com/jackson-marcus)
[![Email](https://img.shields.io/badge/Email-contact-D14836?logo=gmail&logoColor=white)](mailto:wajahatanees41@gmail.com)

</div>
