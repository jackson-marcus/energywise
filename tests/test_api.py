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


@pytest.fixture()
def mnv_client(tmp_path):
    """A client over a portfolio long enough for a weather-normalized baseline."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_meters import generate

    meters, _ = generate(n_buildings=3, n_days=400, seed=7)
    cfg = get_config()
    saved = (
        cfg["data"]["artifacts_dir"],
        cfg["data"]["processed_dir"],
        cfg["forecast"]["lgbm"]["n_estimators"],
    )
    art, proc = tmp_path / "artifacts", tmp_path / "processed"
    art.mkdir()
    proc.mkdir()
    cfg["data"]["artifacts_dir"], cfg["data"]["processed_dir"] = str(art), str(proc)
    cfg["forecast"]["lgbm"]["n_estimators"] = 60
    meters.to_parquet(proc / "meters.parquet", index=False)
    (art / "analysis.json").write_text(
        json.dumps(
            {
                "1": {
                    "mape": 0.1,
                    "anomalies": [],
                    "baseload": {"baseload_ratio": 0.4},
                    "recommendations": [
                        {"action": "a", "detail": "d", "est_annual_kwh": 9000, "est_annual_usd": 1350}
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    for cache in (routes._analysis, routes._meters, routes._verifier):
        cache.cache_clear()
    yield TestClient(create_app())
    (
        cfg["data"]["artifacts_dir"],
        cfg["data"]["processed_dir"],
        cfg["forecast"]["lgbm"]["n_estimators"],
    ) = saved
    for cache in (routes._analysis, routes._meters, routes._verifier):
        cache.cache_clear()


def test_verify_refuses_a_short_reporting_period_without_fitting_a_model(mnv_client):
    body = mnv_client.get("/building/1/verify", params={"reporting_days": 2}).json()

    assert body["verdict"] == "not_verifiable"
    assert body["refused_at"] == "validate"
    assert body["savings"] is None
    assert body["baseline_model"] is None
    assert [s["status"] for s in body["stages"]] == ["ok", "ok", "refused", "skipped", "skipped", "skipped"]


def test_verify_reports_savings_against_the_claim_from_analysis_json(mnv_client):
    body = mnv_client.get("/building/1/verify", params={"reporting_days": 30}).json()

    assert body["refused_at"] is None, body["reason"]
    savings = body["savings"]
    assert savings["avoided_kwh"] == pytest.approx(
        savings["counterfactual_kwh"] - savings["metered_kwh"], abs=0.2
    )
    assert savings["min_detectable_fraction"] == pytest.approx(
        savings["uncertainty_kwh"] / savings["counterfactual_kwh"], abs=1e-4
    )
    # The verdict is the comparison, not a relabelling of the sign of the saving.
    avoided, envelope = savings["avoided_kwh"], savings["uncertainty_kwh"]
    expected = "indistinguishable_from_noise"
    if avoided > envelope:
        expected = "verified_savings"
    elif avoided < -envelope:
        expected = "verified_increase"
    assert savings["verdict"] == expected == body["verdict"]
    # The claim comes from the recommendations models.analyze wrote.
    assert body["reconciliation"]["claimed_annual_usd"] == 1350
    assert body["reconciliation"]["claimed_annual_kwh"] == 9000


def test_a_refusal_carries_the_failing_checks_on_the_stage_that_refused(mnv_client):
    """The dashboard explains a refusal from the refusing stage's own output.

    Skipped stages carry no output at all, so the failing checks have to be
    read off the stage named by `refused_at` -- reading the last stage instead
    silently produces an empty explanation.
    """
    body = mnv_client.get("/building/1/verify", params={"reporting_days": 2}).json()

    refused = next(s for s in body["stages"] if s["stage"] == body["refused_at"])
    failing = [c for c in refused["output"]["checks"] if not c["passed"]]
    assert [c["check"] for c in failing] == ["reporting_length"]
    assert failing[0]["observed"] < failing[0]["limit"]
    assert failing[0]["detail"]
    assert all("output" not in s for s in body["stages"] if s["status"] == "skipped")


def test_verify_unknown_building_is_404(mnv_client):
    assert mnv_client.get("/building/99/verify").status_code == 404


def test_verify_rejects_a_nonsense_reporting_period(mnv_client):
    assert mnv_client.get("/building/1/verify", params={"reporting_days": 0}).status_code == 422
