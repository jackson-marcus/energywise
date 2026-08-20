import json

import pytest
from fastapi.testclient import TestClient

import energywise.api.routes as routes
from energywise.api.main import create_app
from energywise.settings import get_config


@pytest.fixture()
def client(portfolio, tmp_path):
    meters, _ = portfolio
    cfg = get_config()
    orig_art, orig_proc = cfg["data"]["artifacts_dir"], cfg["data"]["processed_dir"]
    art, proc = tmp_path / "artifacts", tmp_path / "processed"
    art.mkdir()
    proc.mkdir()
    cfg["data"]["artifacts_dir"], cfg["data"]["processed_dir"] = str(art), str(proc)
    meters.to_parquet(proc / "meters.parquet", index=False)
    analysis = {
        "1": {
            "mape": 0.08,
            "anomalies": [{"start_hour": 100, "hours": 8, "excess_kwh": 120.0, "peak_z": 4.2}],
            "baseload": {
                "night_baseload_kw": 30.0,
                "occupied_median_kw": 70.0,
                "baseload_ratio": 0.43,
            },
            "recommendations": [
                {
                    "action": "night_baseload_audit",
                    "detail": "x",
                    "est_annual_kwh": 27000,
                    "est_annual_usd": 4050,
                }
            ],
        }
    }
    (art / "analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    routes._analysis.cache_clear()
    routes._meters.cache_clear()
    yield TestClient(create_app())
    cfg["data"]["artifacts_dir"], cfg["data"]["processed_dir"] = orig_art, orig_proc
    routes._analysis.cache_clear()
    routes._meters.cache_clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_portfolio_sorted_by_savings(client):
    body = client.get("/portfolio").json()
    assert body[0]["est_annual_usd_savings"] == 4050


def test_building_drilldown(client):
    body = client.get("/building/1").json()
    assert body["mape"] == 0.08
    assert body["series"]["load_kwh"]
    assert body["recommendations"]


def test_building_404(client):
    assert client.get("/building/99").status_code == 404
