"""Streamlit demo: portfolio savings leaderboard + building drill-down."""

from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

API_URL = os.environ.get("ENERGYWISE_API_URL", "http://localhost:8170")

st.set_page_config(page_title="energywise", page_icon="⚡", layout="wide")
st.title("⚡ energywise")
st.caption("Building energy: weather-driven forecasts, anomalies, priced savings recommendations")


def _ok() -> bool:
    try:
        return httpx.get(f"{API_URL}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


if not _ok():
    st.error(f"API not reachable at {API_URL}. Start it with `make api`.")
    st.stop()

r = httpx.get(f"{API_URL}/portfolio", timeout=60)
if r.status_code != 200:
    st.warning(r.json().get("detail", r.text))
    st.stop()
portfolio = pd.DataFrame(r.json())

c1, c2, c3 = st.columns(3)
c1.metric("Buildings", len(portfolio))
c2.metric("Anomaly events", int(portfolio["n_anomalies"].sum()))
c3.metric("Est. annual savings", f"${portfolio['est_annual_usd_savings'].sum():,.0f}")
st.dataframe(portfolio, use_container_width=True, hide_index=True)

bid = st.selectbox("Drill into building", portfolio["building_id"].tolist())
rb = httpx.get(f"{API_URL}/building/{bid}", timeout=60)
if rb.status_code == 200:
    b = rb.json()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=b["series"]["hour"], y=b["series"]["load_kwh"], name="load kWh"))
    fig.add_trace(
        go.Scatter(x=b["series"]["hour"], y=b["series"]["temp_c"], name="temp °C", yaxis="y2")
    )
    fig.update_layout(
        height=380,
        yaxis_title="kWh",
        yaxis2={"title": "°C", "overlaying": "y", "side": "right"},
        margin={"l": 30, "r": 30, "t": 20, "b": 20},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"Forecast MAPE {b['mape']:.1%} · night baseload {b['baseload']['night_baseload_kw']} kW "
        f"({b['baseload']['baseload_ratio']:.0%} of occupied)"
    )
    for rec in b["recommendations"]:
        st.markdown(f"💡 **{rec['action']}** — {rec['detail']}")
        st.caption(f"≈ {rec['est_annual_kwh']:,} kWh / ${rec['est_annual_usd']:,} per year")
    if b["anomalies"]:
        st.subheader("Anomaly events (test window)")
        st.dataframe(pd.DataFrame(b["anomalies"]), use_container_width=True, hide_index=True)

    st.subheader("Did it actually save anything?")
    st.caption(
        "IPMVP Option C. Fit a weather-normalized baseline on everything before the "
        "changepoint, predict what the building would have used under the reporting "
        "period's weather, and compare — with an interval wide enough that the "
        "comparison means something."
    )
    days = st.slider("Reporting period (days since the change)", 7, 120, 60, step=7)
    rv = httpx.get(f"{API_URL}/building/{bid}/verify", params={"reporting_days": days}, timeout=120)
    if rv.status_code != 200:
        st.warning(rv.json().get("detail", rv.text))
    else:
        v = rv.json()
        if v["refused_at"]:
            st.error(
                f"Refused at the **{v['refused_at']}** stage — no savings figure will be "
                f"reported.\n\n{v['reason']}"
            )
            refused = next(s for s in v["stages"] if s["stage"] == v["refused_at"])
            checks = refused.get("output", {}).get("checks", [])
            for c in [c for c in checks if not c["passed"]]:
                st.caption(
                    f"{c['check']}: observed {c['observed']}, limit {c['limit']} — {c['detail']}"
                )
        else:
            sv, rec = v["savings"], v["reconciliation"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Verdict", v["verdict"].replace("_", " "))
            m2.metric(
                "Avoided energy",
                f"{sv['avoided_kwh']:,.0f} kWh",
                delta=f"± {sv['uncertainty_kwh']:,.0f} kWh at 90%",
                delta_color="off",
            )
            m3.metric("Smallest provable saving", f"{sv['min_detectable_fraction']:.1%}")
            st.caption(
                f"Baseline model CV(RMSE) {v['baseline_model']['cv_rmse']:.1%}, "
                f"NMBE {v['baseline_model']['nmbe']:+.1%}. Error on a window sum grows as "
                f"m^{sv['error_growth_exponent']}; assuming independent residuals would have "
                f"quoted ± {sv['uncertainty_kwh_closed_form']:,.0f} kWh instead."
            )
            if rec["claimed_annual_usd"]:
                if rec["realisation_ratio"] is not None:
                    st.success(
                        f"Measured ${rec['measured_annual_usd']:,.0f}/yr against a claimed "
                        f"${rec['claimed_annual_usd']:,.0f}/yr — realisation ratio "
                        f"{rec['realisation_ratio']:.0%}."
                    )
                elif rec["days_required_to_verify_claim"] is not None:
                    st.info(
                        f"The claimed ${rec['claimed_annual_usd']:,.0f}/yr is too small to "
                        f"resolve in {days} days; it needs about "
                        f"{rec['days_required_to_verify_claim']:,.0f} days of metering."
                    )
                else:
                    st.warning(rec.get("note", "Claim cannot be resolved by metering longer."))
        st.dataframe(
            pd.DataFrame([{"stage": s["stage"], "status": s["status"]} for s in v["stages"]]),
            use_container_width=True,
            hide_index=True,
        )
