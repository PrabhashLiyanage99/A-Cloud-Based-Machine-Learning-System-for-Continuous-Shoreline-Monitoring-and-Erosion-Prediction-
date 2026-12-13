from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.io import loadmat


st.set_page_config(page_title="Kalido Shoreline Model", page_icon="🌊", layout="wide")

px.defaults.template = "plotly_dark"
px.defaults.color_continuous_scale = "Tealgrn"

st.markdown("""
<style>
  :root {color-scheme: dark}
  .stApp {background:radial-gradient(circle at 85% 0%,#12364a 0,#07141f 38%,#040b12 100%);color:#e6f4f7}
  [data-testid="stSidebar"] {background:linear-gradient(180deg,#071923 0%,#061019 100%);border-right:1px solid #173443}
  [data-testid="stSidebar"] * {color:#d9edf1}
  [data-testid="stMetric"] {background:linear-gradient(145deg,#0d202c,#0a1721);border:1px solid #1d4050;border-radius:16px;padding:16px;box-shadow:0 10px 28px #0008}
  [data-testid="stMetricLabel"] {color:#91b9c4}
  [data-testid="stMetricValue"] {color:#f3fbfc}
  .hero {padding:26px 30px;border:1px solid #1e7180;border-radius:22px;background:linear-gradient(110deg,#092a3b,#075d68);color:white;margin-bottom:18px;box-shadow:0 18px 45px #0008}
  .hero h1 {margin:0;font-size:2.05rem}.hero p{opacity:.88;margin:.45rem 0 0}
  .note {padding:14px 16px;border-left:4px solid #f6b84a;background:#2a210f;border-radius:8px;color:#ffe2a6}
  .stTabs [data-baseweb="tab-list"] {gap:8px;background:#07151f;padding:7px;border-radius:13px;border:1px solid #173746}
  .stTabs [data-baseweb="tab"] {height:44px;border-radius:9px;color:#9fc3cc;padding:0 16px}
  .stTabs [aria-selected="true"] {background:#0b5260;color:#fff}
  [data-testid="stDataFrame"] {border:1px solid #1a3a49;border-radius:12px;overflow:hidden}
  div[data-testid="stFileUploaderDropzone"] {background:#0a1d28;border-color:#285267}
  .stButton button, .stDownloadButton button {background:#087e8b;color:white;border:1px solid #24a7b3;border-radius:10px}
  .stAlert {background:#0c202b;border:1px solid #245066;color:#dceff3}
  hr {border-color:#183543}
</style>
<div class="hero"><h1>Kalido Beach Shoreline Simulation</h1><p>Interactive exploration of SHORELINES model output • morphology, forcing and change diagnostics</p></div>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def read_model(source):
    raw = loadmat(source, squeeze_me=True, struct_as_record=False)
    if "O" not in raw:
        raise ValueError("MAT file does not contain the expected O output structure.")
    o = raw["O"]
    data = {name: np.asarray(getattr(o, name)) for name in o._fieldnames}
    return data


def as_space_time(a, n_points, n_times):
    a = np.asarray(a, dtype=float)
    if a.shape == (n_points, n_times): return a
    if a.shape == (n_times, n_points): return a.T
    return a


default_file = Path(__file__).with_name("shorelines_output.mat")
with st.sidebar:
    st.header("Model data")
    uploaded = st.file_uploader("Upload another SHORELINES .mat file", type=["mat"])
    source = uploaded if uploaded else default_file
    st.caption("Using uploaded file" if uploaded else "Using included Kalido simulation")

try:
    O = read_model(source)
except Exception as exc:
    st.error(f"Could not read model output: {exc}")
    st.stop()

x, y = np.asarray(O["x"], float), np.asarray(O["y"], float)
if x.ndim != 2 or y.shape != x.shape:
    st.error("Expected O.x and O.y as matching point × time matrices.")
    st.stop()
n_points, n_times = x.shape
time_days = np.ravel(np.asarray(O.get("time", np.arange(n_times)), float))
if time_days.size != n_times: time_days = np.arange(n_times, dtype=float)

# Relative movement projected onto a local normal of the initial shoreline.
dx_ds, dy_ds = np.gradient(x[:, 0]), np.gradient(y[:, 0])
length = np.hypot(dx_ds, dy_ds); length[length == 0] = 1
nx, ny = -dy_ds / length, dx_ds / length
cross = (x - x[:, [0]]) * nx[:, None] + (y - y[:, [0]]) * ny[:, None]
final_shift = cross[:, -1]

PLOT_STYLE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#07151f",
    font=dict(color="#dceff3"),
    title_font=dict(color="#f2fbfc"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#0a202b", font_color="#ffffff"),
)

with st.sidebar:
    st.header("Display controls")
    state = st.slider("Simulation state", 0, n_times - 1, n_times - 1)
    show_initial = st.toggle("Show initial shoreline", True)
    equal_scale = st.toggle("Equal map scale", True)
    st.divider()
    st.caption("Sign means movement along the calculated local normal. Confirm landward/seaward orientation against a basemap before interpreting erosion or accretion.")

duration = float(time_days[-1] - time_days[0]) if n_times > 1 else 0
max_abs = float(np.nanmax(np.abs(final_shift)))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Shoreline points", f"{n_points}")
c2.metric("Stored states", f"{n_times}")
c3.metric("Simulation duration", f"{duration:,.0f} days", f"{duration/365.25:.1f} years")
c4.metric("Maximum final shift", f"{max_abs:.2f} m")

tabs = st.tabs(["Shoreline evolution", "Change diagnostics", "Wave forcing", "Run assumptions", "Data table"])

with tabs[0]:
    fig = go.Figure()
    if show_initial:
        fig.add_trace(go.Scatter(x=x[:,0], y=y[:,0], mode="lines", name="Initial", line=dict(color="#94a3b8", dash="dash", width=3)))
    fig.add_trace(go.Scatter(x=x[:,state], y=y[:,state], mode="lines+markers", name=f"State {state}", line=dict(color="#007f8b", width=4), marker=dict(size=4), customdata=np.arange(n_points), hovertemplate="Point %{customdata}<br>X %{x:.2f} m<br>Y %{y:.2f} m<extra></extra>"))
    fig.update_layout(**PLOT_STYLE, title=f"Plan view — day {time_days[state]:,.1f}", xaxis_title="Easting / model X (m)", yaxis_title="Northing / model Y (m)", height=590, margin=dict(l=20,r=20,t=55,b=20), legend_orientation="h")
    if equal_scale: fig.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, use_container_width=True)
    st.info("Use the state slider to animate the modeled coastline. Coordinate units are shown exactly as stored in the MAT output.")

with tabs[1]:
    left, right = st.columns([1.25, 1])
    with left:
        heat = go.Figure(go.Heatmap(z=cross, x=time_days, y=np.arange(n_points), colorscale="RdBu", zmid=0, colorbar_title="Shift (m)"))
        heat.update_layout(**PLOT_STYLE, title="Relative shoreline movement through time", xaxis_title="Model time (days)", yaxis_title="Shoreline point", height=480)
        st.plotly_chart(heat, use_container_width=True)
    with right:
        bar = px.bar(x=np.arange(n_points), y=final_shift, color=final_shift, color_continuous_scale="RdBu", color_continuous_midpoint=0, labels={"x":"Shoreline point","y":"Final relative shift (m)","color":"Shift (m)"}, title="Final shift by shoreline point")
        bar.update_layout(**PLOT_STYLE, height=480, showlegend=False)
        st.plotly_chart(bar, use_container_width=True)
    st.markdown('<div class="note"><b>Interpretation caution:</b> this is a geometry-based displacement diagnostic, not automatically “erosion” or “accretion.” The sign depends on normal orientation and should be verified using the land/sea side of the site.</div>', unsafe_allow_html=True)

with tabs[2]:
    hs = as_space_time(O.get("HSo", np.array([])), n_points + 1, n_times)
    tp = as_space_time(O.get("TP", np.array([])), n_points + 1, n_times)
    phi = as_space_time(O.get("PHIo", np.array([])), n_points + 1, n_times)
    def mean_t(a):
        return np.nanmean(a, axis=0) if getattr(a, "ndim", 0) == 2 and a.shape[1] == n_times else np.full(n_times, np.nan)
    forcing = pd.DataFrame({"Day":time_days, "Wave height Hs (m)":mean_t(hs), "Peak period Tp (s)":mean_t(tp), "Wave direction (deg)":mean_t(phi)})
    forcing_fig = px.line(forcing, x="Day", y=[c for c in forcing.columns if c != "Day"], markers=True, title="Spatially averaged forcing stored at each output state")
    forcing_fig.update_layout(**PLOT_STYLE)
    st.plotly_chart(forcing_fig, use_container_width=True)
    a,b,c = st.columns(3)
    a.metric("Hs range", f"{np.nanmin(hs):.2f}–{np.nanmax(hs):.2f} m" if hs.size else "N/A")
    b.metric("Tp range", f"{np.nanmin(tp):.2f}–{np.nanmax(tp):.2f} s" if tp.size else "N/A")
    c.metric("Direction range", f"{np.nanmin(phi):.1f}–{np.nanmax(phi):.1f}°" if phi.size else "N/A")
    if hs.size and np.nanstd(hs) < 1e-9:
        st.warning("This run uses constant wave height. It cannot represent event-to-event or seasonal wave variability.")

with tabs[3]:
    hard = int(np.nanmax(np.asarray(O.get("nhard", [0]), float)))
    nour = int(np.nanmax(np.asarray(O.get("nnour", [0]), float)))
    qs = np.asarray(O.get("QS", []), float)
    assumptions = pd.DataFrame({"Component":["Hard structures","Nourishment","Wave height","Peak period","Sediment transport output QS"], "Detected setting":["Not active" if hard == 0 else "Active", "Not active" if nour == 0 else "Active", f"{np.nanmin(hs):.2f}–{np.nanmax(hs):.2f} m" if hs.size else "Unavailable", f"{np.nanmin(tp):.2f}–{np.nanmax(tp):.2f} s" if tp.size else "Unavailable", f"{np.nanmin(qs):.2f}–{np.nanmax(qs):.2f}" if qs.size else "Unavailable"], "Research meaning":["Jetty/groyne effects are absent unless represented indirectly.","No beach nourishment intervention is simulated.","Constant forcing is a baseline scenario, not measured variability.","Constant period simplifies wave climate.","Zero values may indicate disabled/missing transport rather than physical zero; verify model setup."]})
    st.dataframe(assumptions, use_container_width=True, hide_index=True)
    st.subheader("What this run can support")
    st.write("A baseline visualization of modeled shoreline geometry and its change under the stored forcing. For validation, compare the same dates/points against observed CoastSat or surveyed shorelines and report MAE, RMSE, bias and correlation.")

with tabs[4]:
    state_df = pd.DataFrame({"Point":np.arange(n_points), "X_initial_m":x[:,0], "Y_initial_m":y[:,0], "X_selected_m":x[:,state], "Y_selected_m":y[:,state], "Relative_shift_m":cross[:,state]})
    st.dataframe(state_df, use_container_width=True, hide_index=True)
    st.download_button("Download selected state as CSV", state_df.to_csv(index=False).encode(), file_name=f"kalido_state_{state}.csv", mime="text/csv")
