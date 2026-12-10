"""
Battery SOH dashboard.   Run from the project root:   streamlit run dashboard.py
Needs: artifacts/model.pkl (run `python -m src.pipeline.train_pipeline` first)
"""
import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.pipeline.predict_pipeline import PredictPipeline
from src.components.rul import estimate_rul, battery_status

RAW_COLS = ["terminal_voltage", "terminal_current", "temperature", "time"]

st.set_page_config(page_title="Battery SOH Dashboard", page_icon="🔋", layout="wide")


# ------------------------------------------------------------------ cached helpers
@st.cache_resource
def get_pipeline():
    return PredictPipeline()                      # load the model once


@st.cache_data(show_spinner="Reading file...")
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner="Running model...")
def run_model(df):
    return get_pipeline().Predict(features=df)


# ------------------------------------------------------------------ sidebar: data + settings
st.sidebar.title("🔋 Battery SOH")

sample_files = sorted(glob.glob(os.path.join("Dataset", "B*_discharge_soh.csv")))
modes = ["Sample battery", "Upload CSV"] if sample_files else ["Upload CSV"]
source = st.sidebar.radio("Data source", modes)

if source == "Sample battery":
    names = [os.path.basename(f).split("_")[0] for f in sample_files]
    name = st.sidebar.selectbox("Battery", names)
    df = load_csv(sample_files[names.index(name)])
    label = name
else:
    up = st.sidebar.file_uploader("Discharge CSV (one cycle or a whole battery)", type="csv")
    if up is None:
        st.title("Battery State-of-Health Dashboard")
        st.info("Upload a CSV with columns **terminal_voltage, terminal_current, temperature, time** "
                "(and optionally **cycle**), or choose a sample battery.")
        st.stop()
    df = pd.read_csv(up)
    label = up.name

st.sidebar.divider()
eol = st.sidebar.slider("End-of-life threshold (SOH %)", 50, 90, 70,
                        help="Battery is considered worn out below this SOH. NASA studies use 70%, EVs often use 80%.")
temp_limit = st.sidebar.slider("Temperature warning (°C)", 30, 70, 45)

# ------------------------------------------------------------------ validate + predict
missing = [c for c in RAW_COLS if c not in df.columns]
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()
if "cycle" not in df.columns:
    df = df.assign(cycle=1)                       # single-cycle file

try:
    res = run_model(df)
except Exception as e:
    st.error(f"Could not process this file: {e}")
    st.stop()

# one row per cycle: prediction + temperature (+ measured SOH if the file has it)
cyc_full = pd.DataFrame({"cycle": res["cycles"], "pred": res["pred_curve"]})
cyc_full = cyc_full.merge(df.groupby("cycle").agg(temp_max=("temperature", "max")).reset_index(), on="cycle")
has_true = "SOH" in df.columns
if has_true:
    true = (df.groupby("cycle")["SOH"].first() * 100).rename("true").reset_index()
    true.loc[true["true"] < 50, "true"] = np.nan  # hide failed capacity measurements
    cyc_full = cyc_full.merge(true, on="cycle")

# "Replay": look at the battery as it was at an earlier cycle (the measured curve still shows what really happened)
all_cycles = cyc_full["cycle"].tolist()
if len(all_cycles) >= 12:
    default_n = all_cycles[len(all_cycles) // 2] if source == "Sample battery" else all_cycles[-1]
    upto = st.sidebar.select_slider("Analyse data up to cycle", options=all_cycles, value=default_n,
                                    help="Simulates the battery at an earlier age, so you can compare the "
                                         "forecast with what really happened afterwards.")
else:
    upto = all_cycles[-1]
cyc = cyc_full[cyc_full["cycle"] <= upto].reset_index(drop=True)

latest = float(cyc["pred"].iloc[-1])
delta = latest - float(cyc["pred"].iloc[-11]) if len(cyc) > 10 else None
rul = estimate_rul(cyc["cycle"], cyc["pred"], eol)
status, level = battery_status(latest, eol)

# ------------------------------------------------------------------ header + KPIs
st.title("Battery State-of-Health Dashboard")
st.caption(f"Source: **{label}**  |  {len(cyc)} cycle(s) analysed")

g_col, k_col = st.columns([1, 2])

with g_col:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=latest, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "State of Health"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f2937"},
               "steps": [{"range": [0, eol], "color": "#ef4444"},
                         {"range": [eol, eol + 10], "color": "#f59e0b"},
                         {"range": [eol + 10, 100], "color": "#22c55e"}]}))
    gauge.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    st.plotly_chart(gauge)

with k_col:
    c1, c2, c3 = st.columns(3)
    c1.metric("SOH", f"{latest:.1f}%",
              None if delta is None else f"{delta:+.1f} pts vs 10 cycles ago")

    if rul["status"] == "ok":
        c2.metric("Remaining life", f"~{rul['rul']:.0f} cycles")
        c2.caption(f"Range {rul['low']:.0f} to {rul['high']:.0f} cycles" if rul["n_fits"] > 1
                   else "Short history, treat as a rough estimate")
    elif rul["status"] == "past_eol":
        c2.metric("Remaining life", "0 cycles")
        c2.caption(f"Fell below {eol}% around cycle {rul['eol_cycle']:.0f}")
    elif rul["status"] == "no_trend":
        c2.metric("Remaining life", "n/a")
        c2.caption("No clear downward trend yet")
    else:
        c2.metric("Remaining life", "n/a")
        c2.caption("Needs at least 10 cycles")

    c3.metric("Capacity", f"{res['capacity_ah']:.2f} Ah", help="SOH x rated capacity (2.0 Ah)")

    msg = f"**{status}**: SOH is {latest:.1f}% against an end-of-life threshold of {eol}%."
    {"good": st.success, "warn": st.warning, "bad": st.error}[level](msg)

# ------------------------------------------------------------------ SOH trend
st.subheader("SOH over the battery's life")
fig = go.Figure()
fig.add_trace(go.Scatter(x=cyc["cycle"], y=cyc["pred"], name="Predicted SOH", mode="lines+markers",
                         marker=dict(size=4), line=dict(color="#3b82f6")))
if has_true:
    fig.add_trace(go.Scatter(x=cyc_full["cycle"], y=cyc_full["true"], name="Measured SOH", mode="lines",
                             line=dict(color="#6b7280", dash="dot")))
fig.add_hline(y=eol, line_dash="dash", line_color="#ef4444",
              annotation_text=f"End of life ({eol}%)", annotation_position="top left")
if rul["status"] == "ok":
    last = float(cyc["cycle"].iloc[-1])
    xs = np.linspace(last, rul["eol_cycle"], 30)
    fig.add_trace(go.Scatter(x=xs, y=rul["slope"] * xs + rul["intercept"], name="Forecast",
                             mode="lines", line=dict(color="#f59e0b", dash="dash")))
    fig.add_trace(go.Scatter(x=[rul["eol_cycle"]], y=[eol], mode="markers", name="Estimated end of life",
                             marker=dict(size=12, color="#ef4444", symbol="x")))
if upto < all_cycles[-1]:
    fig.add_vline(x=upto, line_dash="dot", line_color="#6b7280", annotation_text="Now")
ymin = min(eol, float(cyc["pred"].min())) - 5
fig.update_layout(height=420, xaxis_title="Cycle", yaxis_title="SOH (%)", yaxis_range=[ymin, 100],
                  legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig)
if has_true:
    st.caption("Cycles where the measured capacity failed (SOH below 50%) are hidden from the measured line.")
if upto < all_cycles[-1]:
    st.caption(f"Replay mode: the model only sees cycles up to {upto}. The grey line shows what the battery really did afterwards.")

# ------------------------------------------------------------------ temperature + discharge curve
left, right = st.columns(2)

with left:
    st.subheader("Peak temperature per cycle")
    tf = go.Figure(go.Scatter(x=cyc["cycle"], y=cyc["temp_max"], mode="lines", name="Max temperature",
                              line=dict(color="#f97316")))
    tf.add_hline(y=temp_limit, line_dash="dash", line_color="#ef4444",
                 annotation_text=f"Warning ({temp_limit} °C)", annotation_position="top left")
    tf.update_layout(height=340, xaxis_title="Cycle", yaxis_title="°C", showlegend=False,
                     margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(tf)
    hot = int((cyc["temp_max"] > temp_limit).sum())
    (st.warning if hot else st.caption)(f"{hot} cycle(s) exceeded {temp_limit} °C." if hot
                                        else f"No cycle exceeded {temp_limit} °C.")

with right:
    st.subheader("Discharge curve")
    cycles = cyc["cycle"].tolist()
    chosen = st.select_slider("Cycle", options=cycles, value=cycles[-1]) if len(cycles) > 1 else cycles[0]
    vf = go.Figure()
    if len(cycles) > 1 and chosen != cycles[0]:
        ref = df[df["cycle"] == cycles[0]].sort_values("time")
        vf.add_trace(go.Scatter(x=ref["time"], y=ref["terminal_voltage"], name=f"Cycle {cycles[0]} (reference)",
                                mode="lines", line=dict(color="#9ca3af", dash="dot")))
    cur = df[df["cycle"] == chosen].sort_values("time")
    vf.add_trace(go.Scatter(x=cur["time"], y=cur["terminal_voltage"], name=f"Cycle {chosen}",
                            mode="lines", line=dict(color="#3b82f6")))
    vf.update_layout(height=290, xaxis_title="Time (s)", yaxis_title="Terminal voltage (V)",
                     legend=dict(orientation="h", y=1.15), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(vf)
    st.caption("An ageing battery reaches the cut-off voltage sooner, so its curve shifts left.")

# ------------------------------------------------------------------ accuracy + data
with st.expander("How accurate is this?"):
    lobo_path = os.path.join("artifacts", "lobo_results.csv")
    lobo = pd.read_csv(lobo_path) if os.path.exists(lobo_path) else None
    trained_on = set(lobo["battery"]) if lobo is not None else set()

    if has_true:
        ok = cyc_full.dropna(subset=["true"])
        mae = float((ok["pred"] - ok["true"]).abs().mean())
        st.metric("Average error on this file", f"{mae:.1f} SOH points")
        if label in trained_on:
            st.caption(f"{label} was part of the training data, so this number is optimistic. "
                       "The table below is the honest test: each battery predicted by a model that never saw it.")
    if lobo is not None:
        best = lobo.groupby("model")["MAE"].mean().idxmin()
        table = lobo[lobo["model"] == best][["battery", "MAE", "R2"]].copy()
        table["MAE"] = (table["MAE"] * 100).round(2)
        table = table.rename(columns={"MAE": "Error (SOH points)", "R2": "R²"}).round({"R²": 2})
        st.write(f"Unseen-battery test results ({best}):")
        st.dataframe(table, hide_index=True)

with st.expander("Per-cycle results"):
    out = cyc.rename(columns={"pred": "predicted_soh_pct", "temp_max": "max_temp_c", "true": "measured_soh_pct"})
    st.dataframe(out.round(2), hide_index=True)
    st.download_button("Download results (CSV)", out.to_csv(index=False), "soh_results.csv", "text/csv")
