"""
build_lstm_sequences_v2.py
===========================================================
Rebuilds the LSTM sequence dataset with 5 fixes:

  FIX 1  Duplicate row detection  (the 221,121 > 198,072 problem)
  FIX 2  Target = RATE of change (m/yr), not absolute chainage
  FIX 3  alongshore_norm feature  (lets model identify the transect)
  FIX 4  Circular encoding of Dir / wind_dir  (sin + cos)
  FIX 5  Scaler + stats fitted on TRAIN period only (no leakage)

Run:
    cd /d "D:\\Shoeline Research"
    python build_lstm_sequences_v2.py

Outputs (into ./output/):
    lstm_sequences_v2.npz
    transect_alongshore.csv
    scaler_X_v2.pkl
    target_scale_v2.json
    sequence_metadata_v2.csv
===========================================================
"""

import os
import sys
import glob
import json
import pickle

import numpy as np
import pandas as pd

# ----------------------------------------------------------
# CONFIG  -- adjust only if your folder layout differs
# ----------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

LOOKBACK      = 4          # months of ERA5 history per sample
MIN_DT_DAYS   = 20         # ignore pairs closer than this (rate blows up)
MAX_DT_DAYS   = 400        # ignore pairs further apart than this
RATE_CLIP_PCT = (1, 99)    # clip extreme rates at these percentiles
TRAIN_FRAC    = 0.70
VAL_FRAC      = 0.15
UTM_EPSG      = "EPSG:32614"   # UTM Zone 14N -- Matagorda, Texas

os.makedirs(OUT_DIR, exist_ok=True)


def banner(text):
    print("\n" + "=" * 62)
    print(text)
    print("=" * 62)


# ----------------------------------------------------------
# STEP 0 -- locate the master CSV
# ----------------------------------------------------------
banner("STEP 0  Locating master CSV")

CSV_NAME = "ALL_transects_era5_combined_FINAL.csv"
search_spots = [
    os.path.join(PROJECT_DIR, CSV_NAME),
    os.path.join(OUT_DIR, CSV_NAME),
    os.path.join(PROJECT_DIR, "Data", CSV_NAME),
    os.path.join(PROJECT_DIR, "ERA5_dataset", CSV_NAME),
]
hits = [p for p in search_spots if os.path.exists(p)]
if not hits:
    hits = glob.glob(os.path.join(PROJECT_DIR, "**", CSV_NAME), recursive=True)

if not hits:
    print(f"ERROR: could not find {CSV_NAME}")
    print("Searched:")
    for p in search_spots:
        print("   ", p)
    sys.exit(1)

CSV_PATH = hits[0]
print("Found:", CSV_PATH)

df = pd.read_csv(CSV_PATH)
print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
print("Columns:", list(df.columns))


# ----------------------------------------------------------
# STEP 1 -- resolve column names
# ----------------------------------------------------------
banner("STEP 1  Resolving columns")


def find_col(frame, candidates, required=True, label=""):
    low = {c.lower().strip(): c for c in frame.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    for cand in candidates:
        for lc, orig in low.items():
            if cand.lower() in lc:
                return orig
    if required:
        print(f"ERROR: could not find a column for '{label}'")
        print(f"  looked for: {candidates}")
        print(f"  available : {list(frame.columns)}")
        sys.exit(1)
    return None


COL_TID  = find_col(df, ["transect_id"], label="transect id")
COL_DATE = find_col(df, ["dates", "date", "dates UTC"], label="date")
COL_CHAIN = find_col(
    df,
    ["chainage", "chainage (m)", "chainage_m", "shoreline_chainage", "distance"],
    required=False,
    label="chainage",
)

COL_LAT = find_col(df, ["shoreline_cross_lat", "lat"], label="latitude")
COL_LON = find_col(df, ["shoreline_cross_lon", "lon"], label="longitude")
COL_HS  = find_col(df, ["Hs", "swh"], label="wave height")
COL_TP  = find_col(df, ["Tp", "pp1d"], label="wave period")
COL_DIR = find_col(df, ["Dir", "mwd"], label="wave direction")
COL_WS  = find_col(df, ["wind_speed"], label="wind speed")
COL_WD  = find_col(df, ["wind_dir"], label="wind direction")

if COL_CHAIN is None:
    print("\n" + "!" * 62)
    print("The master CSV has NO chainage column.")
    print("Chainage lives in the CoastSat per-transect files")
    print("   (usa_TX_0015_0001.csv ... usa_TX_0015_0393.csv)")
    print("Put that folder path below and re-run:")
    print('   COASTSAT_DIR = r"D:\\Shoeline Research\\Data\\transects"')
    print("!" * 62)
    sys.exit(1)

print(f"transect : {COL_TID}")
print(f"date     : {COL_DATE}")
print(f"chainage : {COL_CHAIN}")
print(f"features : {COL_HS}, {COL_TP}, {COL_DIR}, {COL_WS}, {COL_WD}")

df[COL_DATE] = pd.to_datetime(df[COL_DATE], errors="coerce", utc=True).dt.tz_localize(None)
df = df.dropna(subset=[COL_DATE, COL_CHAIN])


# ----------------------------------------------------------
# FIX 1 -- duplicate detection
# ----------------------------------------------------------
banner("FIX 1  Duplicate check")

n_before = len(df)
n_pairs  = df.duplicated(subset=[COL_TID, COL_DATE]).sum()
n_trans  = df[COL_TID].nunique()
n_dates  = df[COL_DATE].nunique()

print(f"rows                    : {n_before:,}")
print(f"unique transects        : {n_trans:,}")
print(f"unique dates            : {n_dates:,}")
print(f"expected (transect*date): {n_trans * n_dates:,}")
print(f"duplicated (tid, date)  : {n_pairs:,}")

if n_pairs > 0:
    print("\n>>> DUPLICATES FOUND. This was inflating your dataset.")
    print(">>> Keeping the first row of each (transect, date) pair.")
    df = df.drop_duplicates(subset=[COL_TID, COL_DATE], keep="first")
    print(f">>> rows after dedup: {len(df):,}  (removed {n_before - len(df):,})")
else:
    print("\nNo duplicates. Good.")

df = df.sort_values([COL_TID, COL_DATE]).reset_index(drop=True)


# ----------------------------------------------------------
# FIX 3 -- alongshore_norm
# ----------------------------------------------------------
banner("FIX 3  Building alongshore_norm feature")

t = df.groupby(COL_TID)[[COL_LAT, COL_LON]].first().reset_index()
t["num"] = t[COL_TID].astype(str).str.extract(r"(\d+)$").astype(int)
t = t.sort_values("num").reset_index(drop=True)

try:
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", UTM_EPSG, always_xy=True)
    xs, ys = tr.transform(t[COL_LON].values, t[COL_LAT].values)
except ImportError:
    print("pyproj not installed -- using approximate metric conversion")
    lat0 = np.radians(t[COL_LAT].mean())
    xs = t[COL_LON].values * 111320.0 * np.cos(lat0)
    ys = t[COL_LAT].values * 110540.0

seg = np.hypot(np.diff(xs), np.diff(ys))
dist = np.concatenate([[0.0], np.cumsum(seg)])

t["alongshore_m"] = dist
t["alongshore_norm"] = dist / dist.max() if dist.max() > 0 else 0.0

t[[COL_TID, "alongshore_m", "alongshore_norm"]].to_csv(
    os.path.join(OUT_DIR, "transect_alongshore.csv"), index=False
)

print(f"shoreline length : {dist.max()/1000:.2f} km")
print(f"mean spacing     : {seg.mean():.1f} m")
df = df.merge(t[[COL_TID, "alongshore_norm"]], on=COL_TID, how="left")


# ----------------------------------------------------------
# FIX 4 -- circular encoding of directions
# ----------------------------------------------------------
banner("FIX 4  Circular encoding of Dir / wind_dir")
print("Raw degrees are wrong for a NN: 359 and 1 are neighbours")
print("but look 358 apart. Converting to sin + cos.")

df["dir_sin"]  = np.sin(np.radians(df[COL_DIR]))
df["dir_cos"]  = np.cos(np.radians(df[COL_DIR]))
df["wdir_sin"] = np.sin(np.radians(df[COL_WD]))
df["wdir_cos"] = np.cos(np.radians(df[COL_WD]))

FEATURES = [COL_HS, COL_TP, "dir_sin", "dir_cos",
            COL_WS, "wdir_sin", "wdir_cos", "alongshore_norm"]

print(f"\nFeatures: {len(FEATURES)}  (was 5)")
for i, f in enumerate(FEATURES, 1):
    print(f"  {i}. {f}")

df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=FEATURES + [COL_CHAIN])


# ----------------------------------------------------------
# FIX 2 -- rate target + sequence assembly
# ----------------------------------------------------------
banner("FIX 2  Building sequences with RATE target")

X_list, y_list, meta = [], [], []
skipped_dt = 0

for tid, g in df.groupby(COL_TID, sort=False):
    g = g.sort_values(COL_DATE).reset_index(drop=True)
    feat = g[FEATURES].values
    chain = g[COL_CHAIN].values
    dates = g[COL_DATE].values

    for i in range(LOOKBACK, len(g)):
        dt_days = (dates[i] - dates[i - 1]) / np.timedelta64(1, "D")
        if dt_days < MIN_DT_DAYS or dt_days > MAX_DT_DAYS:
            skipped_dt += 1
            continue

        dt_years = dt_days / 365.25
        rate = (chain[i] - chain[i - 1]) / dt_years   # metres per year

        X_list.append(feat[i - LOOKBACK:i, :])
        y_list.append(rate)
        meta.append({
            "transect_id": tid,
            "date": pd.Timestamp(dates[i]),
            "S_prev": chain[i - 1],
            "S_true": chain[i],
            "dt_years": dt_years,
        })

X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.float32)
meta_df = pd.DataFrame(meta)

print(f"sequences built : {len(X):,}")
print(f"skipped (dt)    : {skipped_dt:,}")
print(f"X shape         : {X.shape}")

if len(X) == 0:
    print("ERROR: no sequences produced. Check MIN_DT_DAYS / MAX_DT_DAYS.")
    sys.exit(1)

lo, hi = np.percentile(y, RATE_CLIP_PCT)
n_clip = int(((y < lo) | (y > hi)).sum())
y = np.clip(y, lo, hi)
print(f"\nrate range      : {y.min():.2f} .. {y.max():.2f} m/yr")
print(f"rate mean/std   : {y.mean():.3f} / {y.std():.3f} m/yr")
print(f"clipped         : {n_clip:,} samples outside [{lo:.1f}, {hi:.1f}]")


# ----------------------------------------------------------
# Temporal split, per transect
# ----------------------------------------------------------
banner("SPLIT  70 / 15 / 15 temporally, within each transect")

meta_df = meta_df.reset_index(drop=True)
split_label = np.empty(len(meta_df), dtype=object)

for tid, g in meta_df.groupby("transect_id", sort=False):
    idx = g.sort_values("date").index.values
    n = len(idx)
    a = int(n * TRAIN_FRAC)
    b = int(n * (TRAIN_FRAC + VAL_FRAC))
    split_label[idx[:a]]  = "train"
    split_label[idx[a:b]] = "val"
    split_label[idx[b:]]  = "test"

meta_df["split"] = split_label
tr_m = split_label == "train"
va_m = split_label == "val"
te_m = split_label == "test"

print(f"train : {tr_m.sum():,}")
print(f"val   : {va_m.sum():,}")
print(f"test  : {te_m.sum():,}")


# ----------------------------------------------------------
# FIX 5 -- scale using TRAIN ONLY
# ----------------------------------------------------------
banner("FIX 5  Scaling fitted on TRAIN period only")

from sklearn.preprocessing import StandardScaler

n_feat = X.shape[2]
scaler = StandardScaler()
scaler.fit(X[tr_m].reshape(-1, n_feat))

Xs = scaler.transform(X.reshape(-1, n_feat)).reshape(X.shape).astype(np.float32)

RATE_STD = float(y[tr_m].std())
RATE_MEAN = float(y[tr_m].mean())
ys = ((y - RATE_MEAN) / RATE_STD).astype(np.float32)

print(f"train rate mean : {RATE_MEAN:.4f} m/yr")
print(f"train rate std  : {RATE_STD:.4f} m/yr")
print("Target is GLOBAL-scaled -- no per-transect stats, so this")
print("transfers to a new beach (Kalido) without a long record.")


# ----------------------------------------------------------
# Naive baselines on the test set
# ----------------------------------------------------------
banner("NAIVE BASELINES  (your model must beat these)")

y_te = ys[te_m]
mae_zero = float(np.mean(np.abs(y_te - 0.0)))
mae_mean = float(np.mean(np.abs(y_te - ys[tr_m].mean())))

te_meta = meta_df[te_m].sort_values(["transect_id", "date"])
persist_pred = te_meta.groupby("transect_id")["S_true"].shift(1)
ok = persist_pred.notna()
mae_persist_m = float(
    np.mean(np.abs(te_meta.loc[ok, "S_true"] - persist_pred[ok]))
)

print(f"'no change'      MAE : {mae_zero:.4f}  (z-units)")
print(f"'train mean'     MAE : {mae_mean:.4f}  (z-units)")
print(f"persistence      MAE : {mae_persist_m:.2f} m  (absolute position)")
print("\nAfter training, compute:")
print("    skill = 1 - (mae_lstm / mae_zero)")
print("    skill > 0  ->  the model actually learned something")


# ----------------------------------------------------------
# Save
# ----------------------------------------------------------
banner("SAVING")

npz_path = os.path.join(OUT_DIR, "lstm_sequences_v2.npz")
np.savez_compressed(
    npz_path,
    X_train=Xs[tr_m], y_train=ys[tr_m],
    X_val=Xs[va_m],   y_val=ys[va_m],
    X_test=Xs[te_m],  y_test=ys[te_m],
    S_prev_train=meta_df.loc[tr_m, "S_prev"].values.astype(np.float32),
    S_prev_val=meta_df.loc[va_m, "S_prev"].values.astype(np.float32),
    S_prev_test=meta_df.loc[te_m, "S_prev"].values.astype(np.float32),
    dt_train=meta_df.loc[tr_m, "dt_years"].values.astype(np.float32),
    dt_val=meta_df.loc[va_m, "dt_years"].values.astype(np.float32),
    dt_test=meta_df.loc[te_m, "dt_years"].values.astype(np.float32),
    feature_names=np.array(FEATURES, dtype=object),
)

with open(os.path.join(OUT_DIR, "scaler_X_v2.pkl"), "wb") as f:
    pickle.dump(scaler, f)

with open(os.path.join(OUT_DIR, "target_scale_v2.json"), "w") as f:
    json.dump({
        "rate_mean_m_per_yr": RATE_MEAN,
        "rate_std_m_per_yr": RATE_STD,
        "lookback": LOOKBACK,
        "features": FEATURES,
        "mae_zero_baseline": mae_zero,
        "mae_persistence_m": mae_persist_m,
    }, f, indent=2)

meta_df.to_csv(os.path.join(OUT_DIR, "sequence_metadata_v2.csv"), index=False)

print("lstm_sequences_v2.npz")
print("scaler_X_v2.pkl")
print("target_scale_v2.json")
print("sequence_metadata_v2.csv")
print("transect_alongshore.csv")

banner("DONE")
print(f"X_train shape : {Xs[tr_m].shape}   <-- feature count should be {len(FEATURES)}")
print("\nTo convert a prediction back to metres:")
print("    rate_m_per_yr = y_pred * RATE_STD + RATE_MEAN")
print("    S_pred        = S_prev + rate_m_per_yr * dt_years")