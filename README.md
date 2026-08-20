# EnergyWise — Building Energy Intelligence & Load Optimization Platform

<div align="center">

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Registry-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-blue.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

</div>

> **Smart building energy management platform delivering weather-normalized load forecasts, always-on baseload disaggregation, sub-meter anomaly detection, and ROI-ranked energy conservation recommendations.**

---

## 📖 Executive Summary & Value Proposition

**`energywise`** is a production-grade, end-to-end machine learning system built with strict engineering discipline, reproducible pipelines, and enterprise MLOps best practices. It bridges the gap between theoretical statistical rigor and high-availability operational microservices.

## ⚡ Core Methodologies & Engineering Architecture

### 1. Weather-Driven Electric Load Forecasting
- High-resolution hourly load forecasting using ambient temperature, cooling degree days (CDD), heating degree days (HDD), solar irradiance, and diurnal Fourier schedules.
- Gradient-boosted regression capturing nonlinear thermal inertia and occupancy patterns.

### 2. Baseload Disaggregation & Waste Diagnostics
- Estimates Always-On Baseload (unoccupied hours overnight/weekends) versus weather-sensitive and operational loads.
- Flags abnormal baseload creep caused by malfunctioning HVAC dampers, lighting schedules, or phantom equipment draw.

### 3. Consumption Anomaly Detection Engine
- Real-time dynamic envelope anomaly detection using rolling Z-scores and residual error thresholds.
- Classifies anomaly types: operational spikes, simultaneous heating/cooling, and equipment drift.

### 4. Ranked Energy Conservation Measures (ECM)
- Quantifies annual kWh reduction, peak demand charge savings ($/kW), and carbon offset ($t	ext{CO}_2	ext{e}$).
- Computes simple payback period and net present value (NPV) for prioritized capital planning.

## 📊 Architecture & Pipeline

```mermaid
flowchart LR
    Meters[Smart Meter Telemetry + Weather] --> Forecast[Weather-Normalized Forecaster]
    Meters --> Base[Always-On Baseload Estimator]
    Forecast & Meters --> Anomaly[Dynamic Envelope Anomaly Detector]
    Base & Anomaly --> ECM[Ranked ECM Savings Optimizer]
    ECM --> API[FastAPI :8170] --> UI[Streamlit Energy Portal :8671]
```

## 🛠️ Tech Stack & Engineering Standards
- **Core Engine:** Python 3.12, NumPy, SciPy, Pandas, LightGBM, Statsmodels
- **Serving & UI:** FastAPI, Streamlit, MLflow
- **Testing:** Pytest coverage across forecasting models, baseload routines, and API endpoints


---

## 🚀 Quickstart & Setup Guide

### 1. Prerequisites & Environment Setup
Using **[uv](https://docs.astral.sh/uv/)** for lightning-fast, reproducible dependency resolution:

```bash
# Clone the repository
git clone https://github.com/jackson-marcus/energywise.git
cd energywise

# Install dependencies and pre-commit hooks
uv sync --group dev
```

### 2. Run Test Suite & Code Quality Checks
```bash
# Run unit & integration tests with coverage
uv run pytest --cov

# Run ruff linter and formatting checks
uv run ruff check .
uv run ruff format --check .
```

### 3. Launch Services Locally
```bash
# Start FastAPI REST API (listening on port :8170)
make api
# Or: uv run uvicorn energywise.api.main:app --reload --port 8170

# Start interactive Streamlit dashboard (listening on port :8671)
make ui

# Launch local MLflow Experiment Tracking UI (listening on port :5018)
make mlflow
```

### 4. Run with Docker Compose
```bash
# Spin up the complete microservice stack
docker compose up --build
```

---

## 📂 Repository Layout

```
energywise/
├── .github/workflows/ci.yml       # GitHub Actions CI pipeline (lint, test, build)
├── configs/                      # Configuration files and hyperparameters
├── data/                         # Data directory (raw, interim, processed)
├── scripts/                      # Data generators and operational scripts
├── src/energywise/               # Core Python package
│   ├── api/                      # FastAPI routes, schemas, and endpoints
│   ├── models/                   # Statistical models, ML algorithms, and estimators
│   ├── ui/                       # Streamlit interactive application
│   └── settings.py               # Centralized configuration & environment loader
├── tests/                        # Comprehensive Pytest suite
├── docker-compose.yml            # Multi-service container orchestration
├── Dockerfile                    # Container definition for API service
├── Makefile                      # Standardized project tasks
└── pyproject.toml                # Pinned dependencies and tool configs
```

---

## 👤 Author & Contact

**Jackson Marcus**
- **Email:** [jackson.marcus.work@gmail.com](mailto:jackson.marcus.work@gmail.com)
- **Upwork:** [Jackson Marcus on Upwork](https://www.upwork.com/freelancers/~012235717501ad9c7b)
- **GitHub:** [@jackson-marcus](https://github.com/jackson-marcus)

*Available for machine learning engineering, MLOps, data science, and AI system architecture consulting and contract engagements.*

