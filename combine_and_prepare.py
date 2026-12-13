"""
combine_and_prepare.py
===========================================================
STEP A  combine the 393 CoastSat files into ONE csv
STEP B  average to MONTHLY  (critical -- see below)
STEP C  join to the monthly ERA5 master
STEP D  build LSTM sequences

WHY MONTHLY AVERAGING IS NOT OPTIONAL
-------------------------------------
Measured on transect 0001:
    688 satellite observations, but only 353 distinct months.
    528 of those observations (77%) share a month with another.

ERA5 is monthly. Two observations 10 days apart therefore get
byte-identical input sequences but different targets. The model
cannot win: it is being asked to output two different numbers
for the same input, so it learns their average and the rest
shows up as irreducible loss.

The within-month scatter is 8.69 m. A beach does not move 8.69 m
in ten days -- that is CoastSat measurement error. Averaging
each month removes the duplicate-input problem AND cuts that
error by roughly sqrt(n_obs).

Run:
    cd /d "D:\\Shoeline Research"
    python combine_and_prepare.py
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

LOOKBACK    = 4        # ERA5 months per input sequence (ends on obs month)
MIN_GAP_MO  = 0.9      # skip pairs closer than this
MAX_GAP_MO  = 12.0     # skip pairs further apart than this
CLIP_PCT    = (1, 99)
TRAIN_FRAC  = 0.70
VAL_FRAC    = 0.15
UTM_EPSG    = "EPSG:32614"

os.makedirs(OUT_DIR, exist_ok=True)


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
# STEP A -- combine the 393 CoastSat files
# ==========================================================
banner("STEP A  Combining CoastSat transect files")

if not os.path.isdir(COASTSAT_DIR):
    found = glob.glob(os.path.join(PROJECT_DIR, "**", "usa_TX_0015_timeseries"),
                      recursive=True)
    if found:
        COASTSAT_DIR = found[0]
    else:
        print(f"ERROR: folder not found: {COASTSAT_DIR}")
        sys.exit(1)

print("Folder:", COASTSAT_DIR)
files = sorted(glob.glob(os.path.join(COASTSAT_DIR, "*.csv")))
files = [f for f in files if re.search(r"_\d{4}\.csv$", f)]
print(f"Files : {len(files)}")

if not files:
    print("ERROR: no *_NNNN.csv files in that folder")
    sys.exit(1)

frames, bad = [], []
for fp in files:
    tid = os.path.splitext(os.path.basename(fp))[0]
    try:
        sub = pd.read_csv(fp)
        if sub.shape[1] < 2:
            bad.append((tid, "fewer than 2 columns"))
            continue
        sub = sub.iloc[:, :2]
        sub.columns = ["obs_date", "chainage"]
        sub["transect_id"] = tid
        frames.append(sub)
    except Exception as e:
        bad.append((tid, str(e)[:50]))

if bad:
    print(f"\nSkipped {len(bad)} file(s):")
    for tid, why in bad[:10]:
        print(f"   {tid}: {why}")

cs = pd.concat(frames, ignore_index=True)
cs["obs_date"] = pd.to_datetime(cs["obs_date"], errors="coerce",
                                utc=True).dt.tz_localize(None)
cs["chainage"] = pd.to_numeric(cs["chainage"], errors="coerce")
cs = cs.dropna(subset=["obs_date", "chainage"])
cs = cs.drop_duplicates(subset=["transect_id", "obs_date"], keep="first")

combined_path = os.path.join(OUT_DIR, "ALL_transects_chainage_combined.csv")
cs[["transect_id", "obs_date", "chainage"]].to_csv(combined_path, index=False)

print(f"\nCombined observations : {len(cs):,}")
print(f"Transects             : {cs['transect_id'].nunique()}")
print(f"Date range            : {cs['obs_date'].min().date()} -> "
      f"{cs['obs_date'].max().date()}")
print(f"Chainage range        : {cs['chainage'].min():.1f} .. "
      f"{cs['chainage'].max():.1f} m")
print(f"SAVED -> {combined_path}")


# ==========================================================
# STEP B -- monthly averaging
# ==========================================================
banner("STEP B  Averaging to monthly grid")

cs["month"] = cs["obs_date"].dt.to_period("M").dt.to_timestamp()

within = cs.groupby(["transect_id", "month"])["chainage"].std().dropna()
noise_sd = float(within.median()) if len(within) else float("nan")

mo = (cs.groupby(["transect_id", "month"])
        .agg(chainage=("chainage", "mean"), n_obs=("chainage", "size"))
        .reset_index())

print(f"observations in           : {len(cs):,}")
print(f"monthly records out       : {len(mo):,}")
print(f"collapsed                 : {len(cs) - len(mo):,} "
      f"({100*(len(cs)-len(mo))/len(cs):.1f}%)")
print(f"\nMEASUREMENT NOISE (within-month std) : {noise_sd:.2f} m")
print("This is the floor. No model can beat it on raw observations.")


# ==========================================================
# STEP C -- join to ERA5
# ==========================================================
banner("STEP C  Joining to monthly ERA5")

if not os.path.exists(ERA5_CSV):
    hits = [h for h in glob.glob(os.path.join(PROJECT_DIR, "**",
            "ALL_transects_era5_combined_FINAL.csv"), recursive=True)
            if "venv" not in h.lower()]
    if not hits:
        print("ERROR: ERA5 master csv not found")
        sys.exit(1)
    ERA5_CSV = hits[0]

era = pd.read_csv(ERA5_CSV)
era["dates"] = pd.to_datetime(era["dates"], errors="coerce")
era = era.dropna(subset=["dates", "Hs", "Tp", "Dir", "wind_speed", "wind_dir"])
print(f"ERA5 rows : {len(era):,}  transects: {era['transect_id'].nunique()}")

# ---- alongshore_norm ------------------------------------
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

dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
t["alongshore_m"] = dist
t["alongshore_norm"] = dist / dist.max()
t[["transect_id", "alongshore_m", "alongshore_norm"]].to_csv(
    os.path.join(OUT_DIR, "transect_alongshore.csv"), index=False)
print(f"Shoreline length : {dist.max()/1000:.2f} km")

era = era.merge(t[["transect_id", "alongshore_norm"]],
                on="transect_id", how="left")

# ---- circular direction encoding ------------------------
era["dir_sin"]  = np.sin(np.radians(era["Dir"]))
era["dir_cos"]  = np.cos(np.radians(era["Dir"]))
era["wdir_sin"] = np.sin(np.radians(era["wind_dir"]))
era["wdir_cos"] = np.cos(np.radians(era["wind_dir"]))

ERA_FEATS = ["Hs", "Tp", "dir_sin", "dir_cos",
             "wind_speed", "wdir_sin", "wdir_cos", "alongshore_norm"]

master = mo.merge(
    era[["transect_id", "dates"] + ERA_FEATS],
    left_on=["transect_id", "month"], right_on=["transect_id", "dates"],
    how="inner").drop(columns=["dates"])

master = master.sort_values(["transect_id", "month"]).reset_index(drop=True)
master_path = os.path.join(OUT_DIR, "MASTER_monthly.csv")
master.to_csv(master_path, index=False)

print(f"\nMASTER rows : {len(master):,}  "
      f"transects: {master['transect_id'].nunique()}")
print(f"SAVED -> {master_path}")


# ==========================================================
# STEP D -- sequences
# ==========================================================
banner("STEP D  Building sequences")
print("target = dS, the change in chainage since the previous")
print("         monthly record, in METRES (not a rate -- dividing")
print("         by a small dt would amplify the 8.7 m noise)")

era_idx = {tid: g.sort_values("dates").reset_index(drop=True)
           for tid, g in era.groupby("transect_id", sort=False)}

X_list, y_list, meta = [], [], []
skip_gap = skip_hist = 0

for tid, g in master.groupby("transect_id", sort=False):
    g = g.sort_values("month").reset_index(drop=True)
    ge = era_idx.get(tid)
    if ge is None:
        continue
    e_dates = ge["dates"].values
    e_feat  = ge[ERA_FEATS].values.astype(np.float32)

    months = g["month"].values
    chain  = g["chainage"].values
    nobs   = g["n_obs"].values

    for i in range(1, len(g)):
        gap_mo = (months[i] - months[i - 1]) / np.timedelta64(1, "D") / 30.44
        if gap_mo < MIN_GAP_MO or gap_mo > MAX_GAP_MO:
            skip_gap += 1
            continue

        pos = int(np.searchsorted(e_dates, months[i], side="right"))
        if pos < LOOKBACK:
            skip_hist += 1
            continue

        seq = e_feat[pos - LOOKBACK:pos, :]
        gap_col = np.full((LOOKBACK, 1), gap_mo, dtype=np.float32)

        X_list.append(np.hstack([seq, gap_col]))
        y_list.append(chain[i] - chain[i - 1])
        meta.append({
            "transect_id": tid,
            "month": pd.Timestamp(months[i]),
            "S_prev": float(chain[i - 1]),
            "S_true": float(chain[i]),
            "gap_months": float(gap_mo),
            "n_obs": int(nobs[i]),
        })

FEATURES = ERA_FEATS + ["gap_months"]
X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.float32)
meta_df = pd.DataFrame(meta).reset_index(drop=True)

print(f"\nsequences        : {len(X):,}")
print(f"skipped (gap)    : {skip_gap:,}")
print(f"skipped (history): {skip_hist:,}")
print(f"X shape          : {X.shape}")
for i, f in enumerate(FEATURES, 1):
    print(f"   {i}. {f}")

if len(X) < 500:
    print("ERROR: too few sequences produced.")
    sys.exit(1)

lo, hi = np.percentile(y, CLIP_PCT)
n_clip = int(((y < lo) | (y > hi)).sum())
y = np.clip(y, lo, hi)
print(f"\ndS mean / std : {y.mean():.2f} / {y.std():.2f} m")
print(f"dS range      : {y.min():.1f} .. {y.max():.1f} m")
print(f"clipped       : {n_clip:,}")

if y.std() < 1e-6:
    print("ERROR: target has no variance.")
    sys.exit(1)


# ---- split ----------------------------------------------
banner("SPLIT  70 / 15 / 15 temporally within each transect")

split = np.empty(len(meta_df), dtype=object)
for tid, g in meta_df.groupby("transect_id", sort=False):
    idx = g.sort_values("month").index.values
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
print(f"train dS mean/std : {Y_MEAN:.3f} / {Y_STD:.3f} m")


# ---- baselines ------------------------------------------
banner("NAIVE BASELINES  (in metres, on the test set)")

y_te_m = y[te]
mae_zero = float(np.mean(np.abs(y_te_m)))
rmse_zero = float(np.sqrt(np.mean(y_te_m ** 2)))
mae_mean = float(np.mean(np.abs(y_te_m - y[tr].mean())))

print(f"persistence  (dS = 0)  MAE {mae_zero:7.2f} m   RMSE {rmse_zero:7.2f} m")
print(f"train mean   (dS = mu) MAE {mae_mean:7.2f} m")
if not np.isnan(noise_sd):
    print(f"\nmeasurement noise floor  ~ {noise_sd*np.sqrt(2):.2f} m on a difference")
print("\n>>> Your LSTM must beat the persistence MAE to mean anything.")


# ---- save -----------------------------------------------
banner("SAVING")

np.savez_compressed(
    os.path.join(OUT_DIR, "lstm_sequences_v4.npz"),
    X_train=Xs[tr], y_train=ys[tr],
    X_val=Xs[va],   y_val=ys[va],
    X_test=Xs[te],  y_test=ys[te],
    S_prev_test=meta_df.loc[te, "S_prev"].values.astype(np.float32),
    S_true_test=meta_df.loc[te, "S_true"].values.astype(np.float32),
    gap_test=meta_df.loc[te, "gap_months"].values.astype(np.float32),
    feature_names=np.array(FEATURES, dtype=object),
)

with open(os.path.join(OUT_DIR, "scaler_X_v4.pkl"), "wb") as f:
    pickle.dump(scaler, f)

with open(os.path.join(OUT_DIR, "target_scale_v4.json"), "w") as f:
    json.dump({
        "dS_mean_m": Y_MEAN, "dS_std_m": Y_STD,
        "lookback": LOOKBACK, "features": FEATURES,
        "measurement_noise_m": noise_sd,
        "baseline_persistence_mae_m": mae_zero,
        "baseline_persistence_rmse_m": rmse_zero,
    }, f, indent=2)

meta_df.to_csv(os.path.join(OUT_DIR, "sequence_metadata_v4.csv"), index=False)

for f in ["ALL_transects_chainage_combined.csv", "MASTER_monthly.csv",
          "lstm_sequences_v4.npz", "scaler_X_v4.pkl",
          "target_scale_v4.json", "sequence_metadata_v4.csv",
          "transect_alongshore.csv"]:
    print("  ", f)

banner("DONE  ->  now run:  python train_lstm_v4.py")