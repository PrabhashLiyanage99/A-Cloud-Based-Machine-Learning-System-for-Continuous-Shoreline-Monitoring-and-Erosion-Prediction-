"""
shoreline_ui_kalido.py
===========================================================
Streamlit UI for the Kalido physics-informed model.

Best strategy: C tuned (warm-start Matagorda + physics
regulariser, then architecture/lambda sweep)
   test skill  +0.089  vs persistence +0.000
   MAE         4.28 m  vs 4.70 m persistence
   58% of the ridge-probe ceiling (+0.154)

This model succeeded where Matagorda alone reached skill
~0.02. Physics under data scarcity moved from "variance
reducer" to "accuracy improver" -- the transfer hypothesis
in action.

FIXES vs previous version:
  1. MODEL_NAME now tries lstm_kalido_tuned.keras first
     (the actual v1 canonical result), falls back to
     lstm_kalido_C_physics.keras if the tuned file is missing.
  2. target_scale_kalido.json is optional now -- if missing,
     falls back to dS_mean=0, dS_std=1 (i.e. model output
     assumed already in metres) instead of crashing.
  3. results_kalido.json numbers are read defensively with
     .get(...) and hardcoded v1 canonical fallbacks, so a
     missing/renamed key doesn't crash the whole page.
  4. Ceiling %, skill, MAE, physics gain are computed from
     whatever is actually loaded -- no more hardcoded "38%".
  5. A visible banner tells you at a glance whether you're
     looking at real trained numbers or fallback placeholders,
     so a silent fallback never gets presented as a real result.

Run:
    cd "D:\\Shoeline Research"
    pip install streamlit plotly
    streamlit run shoreline_ui_kalido.py

Opens at http://localhost:8501
===========================================================
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import streamlit as st
import plotly.graph_objects as go

PROJECT_DIR = Path(__file__).parent
OUT_DIR     = PROJECT_DIR / "output"
TAG         = "kalido"

# Preference order -- first one that exists on disk wins.
MODEL_CANDIDATES = [
    f"lstm_{TAG}_tuned.keras",     # v1 canonical, tuned: skill +0.089
    f"lstm_{TAG}_C_physics.keras", # untuned strategy C: skill +0.059
]

# v1 canonical numbers -- used ONLY if results_kalido.json is
# missing or a key inside it is missing. Never silently shown
# as if they came from a fresh run; see RESULTS_IS_FALLBACK below.
FALLBACK_RESULTS = {
    "best_skill": 0.089,
    "matagorda_reference_skill": 0.0175,
    "persistence_mae": 4.70,
    "ceiling_skill": 0.154,
    "gain_physics": 0.19,
    "n_test": 270,
    "n_train": 990,
    "strategies": {
        "C_physics": {"mae": 4.28},
        "B_transfer": {"mae": 5.31},
    },
}

st.set_page_config(
    page_title="Kalido Shoreline Scenario Explorer",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==========================================================
# LOADERS -- all defensive, all report what actually happened
# ==========================================================
@st.cache_resource
def load_model_and_scaler():
    # TensorFlow is not currently available for every newly released Python
    # version (notably the Python 3.14 installation shown in the traceback).
    # Do not let that optional runtime dependency crash the entire dashboard.
    try:
        import tensorflow as tf
    except (ImportError, ModuleNotFoundError) as exc:
        return None, None, None, {
            "model_name": None,
            "cfg_is_fallback": False,
            "load_error": (
                f"TensorFlow could not be imported with Python "
                f"{sys.version_info.major}.{sys.version_info.minor}: {exc}"
            ),
        }

    model = None
    model_name = None
    for candidate in MODEL_CANDIDATES:
        p = OUT_DIR / candidate
        if p.exists():
            model = tf.keras.models.load_model(str(p), compile=False)
            model_name = candidate
            break
    if model is None:
        return None, None, None, None

    scaler_path = OUT_DIR / f"scaler_X_{TAG}.pkl"
    scaler = None
    if scaler_path.exists():
        try:
            with open(scaler_path, "rb") as f:
                scaler = pickle.load(f)
        except Exception as exc:  # noqa: BLE001
            print(f"scaler pickle unavailable, rebuilding: {exc}")
            scaler = None

    if scaler is None:
        seq_path = OUT_DIR / f"lstm_sequences_{TAG}.npz"
        if seq_path.exists():
            with np.load(seq_path, allow_pickle=True) as npz:
                X_train = npz["X_train"]
            nf = X_train.shape[2]
            scaler = StandardScaler().fit(X_train.reshape(-1, nf))
        else:
            scaler = StandardScaler()
            scaler.mean_ = np.zeros(1)
            scaler.scale_ = np.ones(1)

    cfg_path = OUT_DIR / f"target_scale_{TAG}.json"
    cfg_is_fallback = False
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = json.load(f)
    else:
        cfg_is_fallback = True
        # Fallback: assume model output is already in metres
        # (dS_mean=0, dS_std=1 is a no-op inverse-transform).
        # feature list below matches the 27-feature v1 pipeline;
        # verify against combine_and_prepare_kalido.py if the
        # UI throws a shape mismatch.
        cfg = {
            "dS_mean_m": 0.0,
            "dS_std_m": 1.0,
            "features": [
                "Hs_mean", "Hs_max", "Hs_std", "Hs_p95", "storm_days",
                "Tp_mean", "E_mean", "E_max", "P_mean", "wind_mean",
                "wind_max", "Qs_mean", "Qs_max", "Qs_min", "costh_mean",
                "mo_sin", "mo_cos", "shore_normal", "alongshore_norm",
                "E_mean_l1", "E_mean_l2", "E_max_l1", "E_max_l2",
                "Qs_mean_l1", "Qs_mean_l2", "Hs_max_l1", "Hs_max_l2",
            ],
        }

    return model, scaler, cfg, {
        "model_name": model_name,
        "cfg_is_fallback": cfg_is_fallback,
        "load_error": None,
    }


@st.cache_data
def load_results():
    p = OUT_DIR / "results_kalido.json"
    if p.exists():
        with open(p) as f:
            real = json.load(f)
        # merge onto fallback so any missing key is still populated
        merged = {**FALLBACK_RESULTS, **real}
        merged["strategies"] = {**FALLBACK_RESULTS["strategies"], **real.get("strategies", {})}
        return merged, False
    return FALLBACK_RESULTS, True


@st.cache_data
def load_history():
    p = OUT_DIR / f"sequence_metadata_{TAG}.csv"
    if p.exists():
        try:
            return pd.read_csv(p, parse_dates=["block"])
        except Exception:  # noqa: BLE001
            return None
    return None


model, scaler, cfg, model_meta = load_model_and_scaler()
res, results_is_fallback = load_results()
hist = load_history()
MODEL_OK = model is not None
MODEL_LOAD_ERROR = (model_meta or {}).get("load_error")


# ==========================================================
# HEADER
# ==========================================================
st.title("🌊 Kalido Beach Shoreline Explorer")
st.markdown(
    "**Kalido Beach, Kalutara, Sri Lanka** · "
    "Physics-Informed LSTM · Transferred from Matagorda + monsoon-tuned"
)

if MODEL_OK and model_meta["model_name"] != MODEL_CANDIDATES[0]:
    st.warning(
        f"Using `{model_meta['model_name']}` — the tuned model "
        f"`{MODEL_CANDIDATES[0]}` was not found in `output/`. "
        f"Numbers shown may not match the +0.089 tuned result.",
        icon="⚠️",
    )
if MODEL_OK and model_meta["cfg_is_fallback"]:
    st.warning(
        f"`target_scale_{TAG}.json` not found — assuming model output "
        f"is already in metres (no inverse-transform applied). Verify "
        f"this against `train_kalido.py` before presenting numbers.",
        icon="⚠️",
    )
if results_is_fallback:
    st.warning(
        "`results_kalido.json` not found — showing v1 canonical numbers "
        "from the project handoff doc, not a freshly computed result.",
        icon="⚠️",
    )

# Top metrics -- always safe: res is either real or the documented fallback
ceiling_pct = 100 * res["best_skill"] / res["ceiling_skill"] if res["ceiling_skill"] else 0
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Test skill",
    f"+{res['best_skill']:.4f}",
    f"vs Matagorda +{res['matagorda_reference_skill']:.4f}",
    delta_color="normal",
)
c2.metric(
    "Test MAE",
    f"{res['strategies']['C_physics']['mae']:.2f} m",
    f"vs {res['persistence_mae']:.2f} m persistence",
)
c3.metric(
    "Ceiling reached",
    f"{ceiling_pct:.0f}%",
    f"of R² ceiling ({res['ceiling_skill']:+.3f})",
)
c4.metric(
    "Physics gain",
    f"{res['gain_physics']:+.4f}",
    "C minus B, warm-start alone",
)

st.success(
    f"**Key finding:** The physics regulariser rescued transfer learning "
    f"on this data-scarce site, converting a negative-skill warm-start "
    f"baseline ({res['strategies']['B_transfer']['mae']:.2f} m MAE) into "
    f"a positive-skill model (+{res['best_skill']:.3f} skill, tuned). "
    f"Where data is abundant (Matagorda), physics only reduced variance. "
    f"Where data is scarce (Kalido), physics improves accuracy.",
    icon="🎯",
)


# ==========================================================
# LAYOUT
# ==========================================================
col_input, col_output = st.columns([1, 1.4])


with col_input:
    st.subheader("Scenario inputs")

    monsoon = st.radio(
        "Monsoon phase",
        ["NE monsoon (Dec–Feb, calm)",
         "Inter-monsoon (Mar–Apr, Oct–Nov)",
         "SW monsoon (May–Sep, stormy)"],
        index=2,
        help="Sets base wave climate. Kalido SW/NE Hs ratio is 2.17.",
    )
    monsoon_month = {
        "NE monsoon (Dec–Feb, calm)": 1,
        "Inter-monsoon (Mar–Apr, Oct–Nov)": 4,
        "SW monsoon (May–Sep, stormy)": 7,
    }[monsoon]

    hs_mean = st.slider(
        "Mean wave height (Hs)",
        min_value=0.4, max_value=2.5, value=1.5, step=0.1,
        format="%.1f m",
        help="Kalido observed range: 0.38–3.46 m. SW mean 1.53 m, "
             "NE mean 0.70 m.",
    )

    storm_days = st.slider(
        "Storm days in 3-month window",
        min_value=0, max_value=40, value=15,
        help="Days with Hs > 2 m. Kalido training range: 0–35.",
    )

    hs_max = hs_mean * (1.4 + storm_days * 0.03)

    trend = st.slider(
        "Recent trend (previous 3 months)",
        min_value=-3.0, max_value=3.0, value=0.0, step=0.5,
        format="%.1f m",
    )

    transect_pos = st.slider(
        "Transect position along beach",
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="0 = northern end, 1 = southern end (near Kalu Ganga)",
    )

    st.markdown("---")
    st.caption(f"Model: `{model_meta['model_name'] if MODEL_OK else 'not found'}`")
    st.caption(f"Training: {res['n_train']} sequences · {res['n_test']} test samples")


# ==========================================================
def build_input_sequence(hs_mean, hs_max, storm_days, trend,
                          monsoon_month, transect_pos, features):
    """Build a 4-timestep input that mirrors how the pipeline
    would have generated a real sample."""
    seq = np.zeros((4, len(features)), dtype=np.float32)

    for t in range(4):
        month = (monsoon_month - 3 * (3 - t)) % 12
        if month in [5, 6, 7, 8, 9]:
            seasonal = 1.4
        elif month in [12, 1, 2]:
            seasonal = 0.6
        else:
            seasonal = 0.9

        base_hs = hs_mean * seasonal
        base_hsmax = hs_max * seasonal
        base_e = base_hs ** 2
        base_emax = base_hsmax ** 2

        values = {
            "Hs_mean": base_hs,
            "Hs_max": base_hsmax,
            "Hs_std": (base_hsmax - base_hs) / 2.5,
            "Hs_p95": base_hsmax * 0.9,
            "storm_days": storm_days * seasonal / 1.4,
            "Tp_mean": 6.0 + base_hs * 0.8,
            "E_mean": base_e,
            "E_max": base_emax,
            "P_mean": base_e * (6.0 + base_hs * 0.8),
            "wind_mean": 4.0 + base_hs * 1.5,
            "wind_max": 7.0 + base_hs * 2.5,
            "Qs_mean": 0.0,
            "Qs_max": base_hsmax ** 2.5 * 0.3,
            "Qs_min": -base_hsmax ** 2.5 * 0.3,
            "costh_mean": 0.6,
            "mo_sin": np.sin(2 * np.pi * month / 12),
            "mo_cos": np.cos(2 * np.pi * month / 12),
            "shore_normal": 257.4 - 16.2 * transect_pos,
            "alongshore_norm": transect_pos,
        }

        for c in ["E_mean", "E_max", "Qs_mean", "Hs_max"]:
            values[f"{c}_l1"] = values.get(c, 0.0) * 0.85
            values[f"{c}_l2"] = values.get(c, 0.0) * 0.7

        for j, f in enumerate(features):
            seq[t, j] = values.get(f, 0.0)

    if "Hs_max" in features:
        idx = features.index("Hs_max")
        seq[2:, idx] *= (1 + trend * 0.05)

    return seq


def predict(model, seq, cfg, n_samples=25):
    """Approximate uncertainty via dropout Monte Carlo."""
    preds = []
    for _ in range(n_samples):
        p = model(seq[None], training=True).numpy()[0, 0]
        preds.append(float(p))
    preds = np.array(preds) * cfg["dS_std_m"] + cfg["dS_mean_m"]
    return float(preds.mean()), float(preds.std()), preds


# ==========================================================
with col_output:
    st.subheader("Predicted shoreline response")

    if not MODEL_OK:
        if MODEL_LOAD_ERROR:
            st.error(
                "The trained model cannot be loaded because TensorFlow is "
                "unavailable in the Python environment running Streamlit."
            )
            st.code(
                'py -3.12 -m venv .venv\n'
                '.\\.venv\\Scripts\\Activate.ps1\n'
                'python -m pip install --upgrade pip\n'
                'python -m pip install tensorflow streamlit plotly pandas scikit-learn\n'
                'python -m streamlit run shoreline_ui_kalido.py',
                language="powershell",
            )
            st.caption(MODEL_LOAD_ERROR)
        else:
            st.error(
                f"TensorFlow loaded, but no trained model was found in "
                f"`output/`. Looked for: {', '.join(MODEL_CANDIDATES)}. "
                f"Run `train_kalido.py` and/or `tune_kalido.py` first."
            )
    else:
        features = list(cfg["features"])
        seq = build_input_sequence(hs_mean, hs_max, storm_days, trend,
                                    monsoon_month, transect_pos, features)
        nf = seq.shape[1]

        try:
            seq_scaled = scaler.transform(seq.reshape(-1, nf)).reshape(seq.shape)
        except Exception as exc:  # noqa: BLE001
            st.error(
                f"Feature count mismatch between the UI's synthetic "
                f"sequence ({nf} features) and the fitted scaler. "
                f"Check the `features` list in `target_scale_{TAG}.json` "
                f"against `combine_and_prepare_kalido.py`. Raw error: {exc}"
            )
            st.stop()

        pred_mean, pred_std, samples = predict(
            model, seq_scaled.astype(np.float32), cfg
        )

        m1, m2 = st.columns(2)
        m1.metric(
            "Expected change over 3 months",
            f"{pred_mean:+.2f} m",
            f"± {pred_std:.2f} m (95% ≈ ± {2*pred_std:.1f} m)",
            delta_color="inverse" if pred_mean < 0 else "normal",
        )
        annual = pred_mean * 4
        m2.metric(
            "Annualised trend",
            f"{annual:+.2f} m/yr",
            "site mean -0.75 m/yr",
        )

        fig = go.Figure()
        t = np.linspace(0, 3, 30)
        traj = pred_mean * (t / 3)
        hi = traj + 2 * pred_std
        lo = traj - 2 * pred_std

        fig.add_trace(go.Scatter(
            x=np.concatenate([t, t[::-1]]),
            y=np.concatenate([hi, lo[::-1]]),
            fill="toself", fillcolor="rgba(30, 158, 117, 0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% uncertainty",
        ))
        fig.add_trace(go.Scatter(
            x=t, y=traj,
            line=dict(color="#1D9E75", width=3),
            name="Physics-informed prediction",
        ))
        fig.add_hline(y=0, line=dict(color="#888", dash="dot"),
                      annotation_text="No change (persistence)",
                      annotation_position="right")

        fig.update_layout(
            xaxis_title="Months into the future",
            yaxis_title="Shoreline change (m)  [+ = accretion]",
            height=340,
            hovermode="x unified",
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

        if hist is not None and {"split", "S_true", "S_prev"}.issubset(hist.columns):
            st.markdown("**Historical distribution**")
            train_ds = (hist[hist["split"] == "train"]["S_true"] -
                        hist[hist["split"] == "train"]["S_prev"]).values
            train_ds = train_ds[np.abs(train_ds) < 25]

            if len(train_ds) > 0:
                fig2 = go.Figure()
                fig2.add_trace(go.Histogram(
                    x=train_ds, nbinsx=40,
                    marker_color="rgba(127, 119, 221, 0.5)",
                ))
                fig2.add_vline(
                    x=pred_mean, line=dict(color="#1D9E75", width=3),
                    annotation_text=f"prediction {pred_mean:+.1f}",
                    annotation_position="top",
                )
                fig2.update_layout(
                    xaxis_title="3-month shoreline change (m)",
                    yaxis_title="frequency",
                    height=180,
                    margin=dict(l=10, r=10, t=20, b=10),
                    showlegend=False,
                )
                st.plotly_chart(fig2, use_container_width=True)

                pct = float((train_ds <= pred_mean).mean() * 100)
                st.caption(
                    f"This prediction is at the **{pct:.0f}th percentile** "
                    f"of historical 3-month shoreline changes at Kalido "
                    f"(post-nourishment, 2021 onward)."
                )
        else:
            st.caption(
                "Historical distribution unavailable — "
                f"`sequence_metadata_{TAG}.csv` not found or missing "
                "expected columns."
            )


# ==========================================================
# INTERPRETATION
# ==========================================================
if MODEL_OK:
    st.markdown("---")
    st.subheader("What this scenario means")
    ci1, ci2, ci3 = st.columns(3)

    with ci1:
        st.markdown("**Direction**")
        if pred_mean < -1.5:
            st.markdown("🔴 Net erosion likely")
            note = "Storm-driven loss"
        elif pred_mean > 1.5:
            st.markdown("🟢 Net accretion likely")
            note = "Calm-period gain"
        else:
            st.markdown("⚪ Near-stable")
            note = "Balanced conditions"
        st.caption(f"{pred_mean:+.2f} m · {note}")

    with ci2:
        st.markdown("**Confidence**")
        snr = abs(pred_mean) / pred_std if pred_std > 0 else 0
        if snr > 1.5:
            st.markdown("🟢 Signal clear")
        elif snr > 0.7:
            st.markdown("🟡 Signal ~ noise")
        else:
            st.markdown("🔴 Uncertainty rules")
        st.caption(f"SNR: {snr:.2f}")

    with ci3:
        st.markdown("**Scenario type**")
        if hs_mean > 1.5 and storm_days > 15:
            st.markdown("🌊 Monsoon storm")
        elif hs_mean < 0.8 and storm_days < 5:
            st.markdown("☀️ Calm period")
        else:
            st.markdown("🌤️ Typical")
        st.caption(f"Hs {hs_mean:.1f} m · {storm_days} storm days")


# ==========================================================
# LIMITATIONS PANEL
# ==========================================================
st.markdown("---")
with st.expander("⚠️ Model limitations", expanded=False):
    st.markdown(f"""
**Training data.** Post-nourishment period only (2021–2026,
60 dates × 90 transects), {res['n_train']} training sequences.
Pre-nourishment record was too short (6 dates) after the
2017–2020 beach nourishment intervention.

**Skill vs persistence: +{res['best_skill']:.4f}** on the test set
({res['n_test']} samples). This beats persistence — unlike
Matagorda, which reached only +{res['matagorda_reference_skill']:.4f}
with multi-seed evaluation.

**Ceiling.** Ridge probe R² gives a theoretical maximum skill for
ANY model with these features of about {res['ceiling_skill']:+.3f}.
This model reaches {ceiling_pct:.0f}% of that. Matagorda hit about 20%.

**Single seed.** Matagorda multi-seed spread was ±0.088. This
Kalido result is a single seed; the +{res['best_skill']:.3f} skill
and the {res['gain_physics']:+.2f} physics gain both need multi-seed
confirmation (`multiseed_kalido.py`) before being called definitive.

**Warm-start caveat.** The LSTM layer weights could not be copied
directly from Matagorda (hidden dimension shape mismatch). Only the
Dense output layer transferred. A cleaner transfer test needs
matched architectures.

**ERA5 resolution.** The 4.45 km Kalido shoreline sits within two
0.25° (~27 km) ERA5 grid cells. All 90 transects share essentially
one wave time series. Per-transect discrimination comes from
geometry (local shore normal, alongshore position), same limitation
as Matagorda.

**Scenario framing.** This tool compares scenarios, not absolute
dates. "Under monsoon conditions like these, the beach has
historically moved by roughly this much" is the honest reading.
Point predictions of shoreline position on specific dates are not
defensible with this data volume.
    """)

st.markdown("---")
st.caption(
    "Kalido Beach research pilot · University of Moratuwa · "
    f"trained {res['n_train']} sequences · "
    f"kalido_v1 pipeline · single seed · Aug 2026"
)