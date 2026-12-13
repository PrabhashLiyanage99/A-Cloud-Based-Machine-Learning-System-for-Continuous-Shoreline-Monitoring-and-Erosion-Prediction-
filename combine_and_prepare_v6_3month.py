"""
combine_and_prepare_v6_3mo.py
===========================================================
WHY THIS VERSION EXISTS
-----------------------
v4 produced skill = -0.027, i.e. no skill. The cause was NOT
measurement noise. Measured on transect 0001:

    signal 18.5 m  vs  noise 6.7 m   ->  SNR 2.78

The signal is there. The problem is that monthly-averaged ERA5
at a single grid point cannot explain it. A ridge regression
given every physics feature worth having tops out at:

    monthly change   R2 = 0.072

So even a perfect model scores about +0.028 skill at monthly
resolution. There is almost nothing to win.

Changing the target timescale changes everything:

    timescale     R2      best possible skill
    1 month     0.056        +0.028
    3 month     0.176        +0.092
    6 month     0.310        +0.170

Month-to-month movement is mostly weather noise. SEASONAL
movement -- summer accretion, winter erosion -- is a real
wave-driven response, and it is predictable.

WHAT CHANGED FROM v4
--------------------
  1  target is change over SEASON_MONTHS, not one month
  2  each block keeps Hs mean AND max AND std, so storms
     survive the averaging instead of being flattened
  3  wave angle relative to the shore normal, plus the CERC
     longshore transport proxy Hs^2.5 * sin(2*theta)
  4  month-of-year sin/cos, so the model can see the season
  5  lagged block features for longer memory

Run:
    cd /d "D:\\Shoeline Research"
    python combine_and_prepare_v6_3mo.py

Then edit train_lstm_v4.py: change "v4" to "v6_3mo" in the two
load paths near the top, and run it.
===========================================================
"""

import os
import re
import sys
import glob
import json
import pickle

import numpy as np
import pandas as pd

# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------
PROJECT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(PROJECT_DIR, "Data")
COASTSAT_DIR = os.path.join(DATA_DIR, "usa_TX_0015_timeseries")
ERA5_CSV     = os.path.join(DATA_DIR, "ALL_transects_era5_combined_FINAL.csv")
OUT_DIR      = os.path.join(PROJECT_DIR, "output")

SEASON_MONTHS = 3       # <<< try 3 first, then 6
LOOKBACK      = 4       # blocks of history (4 x 3mo = 1 year)
MIN_OBS_BLOCK = 2       # a block needs at least this many satellite fixes
CLIP_PCT      = (1, 99)
TRAIN_FRAC    = 0.70
VAL_FRAC      = 0.15
UTM_EPSG      = "EPSG:32614"

os.makedirs(OUT_DIR, exist_ok=True)
FREQ = {1: "MS", 3: "QS", 6: "2QS", 12: "YS"}.get(SEASON_MONTHS, "QS")


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
banner(f"STEP A  Combining CoastSat files  (season = {SEASON_MONTHS} mo)")

if not os.path.isdir(COASTSAT_DIR):
    f = glob.glob(os.path.join(PROJECT_DIR, "**", "usa_TX_0015_timeseries"),
                  recursive=True)
    if not f:
        print(f"ERROR: folder not found: {COASTSAT_DIR}")
        sys.exit(1)
    COASTSAT_DIR = f[0]

files = [f for f in sorted(glob.glob(os.path.join(COASTSAT_DIR, "*.csv")))
         if re.search(r"_\d{4}\.csv$", f)]
print(f"Folder : {COASTSAT_DIR}")
print(f"Files  : {len(files)}")
if not files:
    sys.exit("ERROR: no *_NNNN.csv files found")

frames = []
for fp in files:
    try:
        sub = pd.read_csv(fp).iloc[:, :2]
        sub.columns = ["obs_date", "chainage"]
        sub["transect_id"] = os.path.splitext(os.path.basename(fp))[0]
        frames.append(sub)
    except Exception as e:
        print(f"  skipped {os.path.basename(fp)}: {str(e)[:40]}")

cs = pd.concat(frames, ignore_index=True)
cs["obs_date"] = pd.to_datetime(cs["obs_date"], errors="coerce",
                               utc=True).dt.tz_localize(None)
cs["chainage"] = pd.to_numeric(cs["chainage"], errors="coerce")
cs = cs.dropna(subset=["obs_date", "chainage"])
cs = cs.drop_duplicates(subset=["transect_id", "obs_date"])

cs[["transect_id", "obs_date", "chainage"]].to_csv(
    os.path.join(OUT_DIR, "ALL_transects_chainage_combined.csv"), index=False)

print(f"observations : {len(cs):,}   transects: {cs['transect_id'].nunique()}")


# ==========================================================
banner("STEP B  Aggregating shoreline into seasonal blocks")

cs["block"] = cs["obs_date"].dt.to_period(
    f"{SEASON_MONTHS}M" if SEASON_MONTHS > 1 else "M").dt.to_timestamp()

within = cs.groupby(["transect_id", "block"])["chainage"].std().dropna()
noise_sd = float(within.median()) if len(within) else float("nan")

blk = (cs.groupby(["transect_id", "block"])
         .agg(chainage=("chainage", "mean"), n_obs=("chainage", "size"))
         .reset_index())
blk = blk[blk["n_obs"] >= MIN_OBS_BLOCK]

print(f"blocks kept  : {len(blk):,}  (needed >= {MIN_OBS_BLOCK} obs each)")
print(f"obs per block: {blk['n_obs'].mean():.1f} average")
print(f"noise per obs: {noise_sd:.2f} m")
print(f"noise on block mean: {noise_sd/np.sqrt(blk['n_obs'].mean()):.2f} m")


# ==========================================================
banner("STEP C  Building ERA5 block features")

if not os.path.exists(ERA5_CSV):
    h = [p for p in glob.glob(os.path.join(PROJECT_DIR, "**",
         "ALL_transects_era5_combined_FINAL.csv"), recursive=True)
         if "venv" not in p.lower()]
    if not h:
        sys.exit("ERROR: ERA5 master csv not found")
    ERA5_CSV = h[0]

era = pd.read_csv(ERA5_CSV)
era["dates"] = pd.to_datetime(era["dates"], errors="coerce")
era = era.dropna(subset=["dates", "Hs", "Tp", "Dir", "wind_speed", "wind_dir"])

# ---- shore orientation from the transect chain -----------
t = era.groupby("transect_id")[["shoreline_cross_lat",
                                "shoreline_cross_lon"]].first().reset_index()
t["num"] = t["transect_id"].str.extract(r"(\d+)$").astype(int)
t = t.sort_values("num").reset_index(drop=True)

try:
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", UTM_EPSG, always_xy=True)
    xs, ys = tf.transform(t["shoreline_cross_lon"].values,
                          t["shoreline_cross_lat"].values)
except ImportError:
    lat0 = np.radians(t["shoreline_cross_lat"].mean())
    xs = t["shoreline_cross_lon"].values * 111320.0 * np.cos(lat0)
    ys = t["shoreline_cross_lat"].values * 110540.0

slope = np.polyfit(xs, ys, 1)[0]
shore_az = np.degrees(np.arctan2(1.0, 1.0 / slope)) % 180.0
shore_normal = (shore_az - 90.0) % 360.0
print(f"shoreline orientation : {shore_az:.1f} deg")
print(f"shore normal          : {shore_normal:.1f} deg")

dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
t["alongshore_norm"] = dist / dist.max()
t[["transect_id", "alongshore_norm"]].to_csv(
    os.path.join(OUT_DIR, "transect_alongshore.csv"), index=False)
print(f"shoreline length      : {dist.max()/1000:.2f} km")

# ---- physics features on the monthly series --------------
theta = np.radians(((era["Dir"] - shore_normal + 180) % 360) - 180)
era["E"]     = era["Hs"] ** 2
era["P"]     = era["Hs"] ** 2 * era["Tp"]
era["Qs"]    = era["Hs"] ** 2.5 * np.sin(2 * theta)
era["costh"] = np.cos(theta)

# waves are identical across transects, so build blocks once
wav = (era.groupby("dates")[["Hs", "Tp", "E", "P", "Qs", "costh"]]
          .mean().sort_index())
wav["block"] = wav.index.to_period(
    f"{SEASON_MONTHS}M" if SEASON_MONTHS > 1 else "M").to_timestamp()

agg = wav.groupby("block").agg(
    Hs_mean=("Hs", "mean"), Hs_max=("Hs", "max"), Hs_std=("Hs", "std"),
    Tp_mean=("Tp", "mean"),
    E_mean=("E", "mean"), E_max=("E", "max"),
    P_mean=("P", "mean"),
    Qs_mean=("Qs", "mean"), Qs_max=("Qs", "max"),
    costh_mean=("costh", "mean"),
).fillna(0.0)

print("\nstorm information preserved via Hs_max / E_max / Hs_std")
print("(a block mean alone flattens the storms that move sand)")

agg["mo_sin"] = np.sin(2 * np.pi * agg.index.month / 12)
agg["mo_cos"] = np.cos(2 * np.pi * agg.index.month / 12)

for lag in (1, 2):
    for c in ("E_mean", "Qs_mean", "Hs_max"):
        agg[f"{c}_l{lag}"] = agg[c].shift(lag)
agg = agg.dropna()

WAVE_FEATS = list(agg.columns)
print(f"\nwave features per block: {len(WAVE_FEATS)}")


# ==========================================================
banner("STEP D  Building sequences")

blk = blk.merge(t[["transect_id", "alongshore_norm"]],
                on="transect_id", how="left")
blk = blk.sort_values(["transect_id", "block"]).reset_index(drop=True)

b_index = {b: i for i, b in enumerate(agg.index)}
A = agg.values.astype(np.float32)

X_list, y_list, meta = [], [], []
skip_gap = skip_hist = 0

for tid, g in blk.groupby("transect_id", sort=False):
    g = g.sort_values("block").reset_index(drop=True)
    bl = g["block"].values
    ch = g["chainage"].values
    nb = g["n_obs"].values
    ashore = float(g["alongshore_norm"].iloc[0])

    for i in range(1, len(g)):
        step = round((bl[i] - bl[i - 1]) / np.timedelta64(1, "D")
                     / (SEASON_MONTHS * 30.44))
        if step != 1:
            skip_gap += 1
            continue

        pos = b_index.get(pd.Timestamp(bl[i]))
        if pos is None or pos < LOOKBACK - 1:
            skip_hist += 1
            continue

        seq = A[pos - LOOKBACK + 1: pos + 1, :]
        if seq.shape[0] != LOOKBACK:
            skip_hist += 1
            continue

        col = np.full((LOOKBACK, 1), ashore, dtype=np.float32)
        X_list.append(np.hstack([seq, col]))
        y_list.append(ch[i] - ch[i - 1])
        meta.append({
            "transect_id": tid,
            "block": pd.Timestamp(bl[i]),
            "S_prev": float(ch[i - 1]),
            "S_true": float(ch[i]),
            "gap_months": float(SEASON_MONTHS),
            "n_obs": int(nb[i]),
        })

FEATURES = WAVE_FEATS + ["alongshore_norm"]
X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.float32)
meta_df = pd.DataFrame(meta).reset_index(drop=True)

print(f"sequences        : {len(X):,}")
print(f"skipped (gap)    : {skip_gap:,}")
print(f"skipped (history): {skip_hist:,}")
print(f"X shape          : {X.shape}")
print(f"features         : {len(FEATURES)}")

if len(X) < 500:
    sys.exit("ERROR: too few sequences. Try MIN_OBS_BLOCK = 1.")

lo, hi = np.percentile(y, CLIP_PCT)
y = np.clip(y, lo, hi)
print(f"\ndS mean / std    : {y.mean():.2f} / {y.std():.2f} m")
print(f"dS range         : {y.min():.1f} .. {y.max():.1f} m")


# ---- split -----------------------------------------------
banner("SPLIT + SCALE")

split = np.empty(len(meta_df), dtype=object)
for tid, g in meta_df.groupby("transect_id", sort=False):
    idx = g.sort_values("block").index.values
    n = len(idx)
    a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    split[idx[:a]] = "train"
    split[idx[a:b]] = "val"
    split[idx[b:]] = "test"

meta_df["split"] = split
tr, va, te = split == "train", split == "val", split == "test"
print(f"train {tr.sum():,} | val {va.sum():,} | test {te.sum():,}")

from sklearn.preprocessing import StandardScaler

nf = X.shape[2]
scaler = StandardScaler().fit(X[tr].reshape(-1, nf))
Xs = scaler.transform(X.reshape(-1, nf)).reshape(X.shape).astype(np.float32)

Y_MEAN = float(y[tr].mean())
Y_STD  = float(y[tr].std())
ys = ((y - Y_MEAN) / Y_STD).astype(np.float32)


# ---- baselines -------------------------------------------
banner("NAIVE BASELINES  (metres, test set)")

y_te = y[te]
mae_p  = float(np.mean(np.abs(y_te)))
rmse_p = float(np.sqrt(np.mean(y_te ** 2)))
print(f"persistence (dS=0)  MAE {mae_p:7.2f} m   RMSE {rmse_p:7.2f} m")
print(f"train mean          MAE {float(np.mean(np.abs(y_te - Y_MEAN))):7.2f} m")
print(f"\nSEASON = {SEASON_MONTHS} months")
print("Expected reachable skill from the ridge probe:")
print("   3 mo -> about +0.09      6 mo -> about +0.17")


# ---- save -------------------------------------------------
banner("SAVING")

np.savez_compressed(
    os.path.join(OUT_DIR, "lstm_sequences_v6_3mo_3mo.npz"),
    X_train=Xs[tr], y_train=ys[tr],
    X_val=Xs[va],   y_val=ys[va],
    X_test=Xs[te],  y_test=ys[te],
    S_prev_test=meta_df.loc[te, "S_prev"].values.astype(np.float32),
    S_true_test=meta_df.loc[te, "S_true"].values.astype(np.float32),
    gap_test=meta_df.loc[te, "gap_months"].values.astype(np.float32),
    feature_names=np.array(FEATURES, dtype=object),
)

with open(os.path.join(OUT_DIR, "scaler_X_v6_3mo.pkl"), "wb") as f:
    pickle.dump(scaler, f)

with open(os.path.join(OUT_DIR, "target_scale_v6_3mo.json"), "w") as f:
    json.dump({
        "dS_mean_m": Y_MEAN, "dS_std_m": Y_STD,
        "season_months": SEASON_MONTHS,
        "lookback": LOOKBACK,
        "features": FEATURES,
        "shore_azimuth_deg": float(shore_az),
        "shore_normal_deg": float(shore_normal),
        "measurement_noise_m": noise_sd,
        "baseline_persistence_mae_m": mae_p,
        "baseline_persistence_rmse_m": rmse_p,
    }, f, indent=2)

meta_df.to_csv(os.path.join(OUT_DIR, "sequence_metadata_v6_3mo.csv"), index=False)

print("  lstm_sequences_v6_3mo.npz")
print("  scaler_X_v6_3mo.pkl")
print("  target_scale_v6_3mo.json")
print("  sequence_metadata_v6_3mo.csv")

banner("NEXT")
print("In train_lstm_v4.py change these two lines:")
print('    "lstm_sequences_v4.npz"  ->  "lstm_sequences_v6_3mo.npz"')
print('    "target_scale_v4.json"   ->  "target_scale_v6_3mo.json"')
print("then:  python train_lstm_v4.py")