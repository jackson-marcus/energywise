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
