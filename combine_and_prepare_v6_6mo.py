"""
combine_and_prepare_v6_6mo.py
===========================================================
Same as v6 but SEASON_MONTHS = 6.

KEY FIX (vs v5): block index uses integer month arithmetic,
NOT pandas to_period() which silently ignores the multiplier.

    month_no  = year * 12 + (month - 1)
    block_idx = month_no // SEASON_MONTHS

This guarantees:
    season 3  ->  obs/block ~ 4-5,  ERA5 months/block = 3
    season 6  ->  obs/block ~ 9-10, ERA5 months/block = 6

Run:
    cd /d "D:\\Shoeline Research"
    python combine_and_prepare_v6_6mo.py

Then in train_lstm_v4.py set the two load paths:
    "lstm_sequences_v6_6mo.npz"
    "target_scale_v6_6mo.json"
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
PROJECT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(PROJECT_DIR, "Data")
COASTSAT_DIR = os.path.join(DATA_DIR, "usa_TX_0015_timeseries")
ERA5_CSV     = os.path.join(DATA_DIR, "ALL_transects_era5_combined_FINAL.csv")
OUT_DIR      = os.path.join(PROJECT_DIR, "output")

SEASON_MONTHS = 6       # ← 6 months
LOOKBACK      = 4
MIN_OBS_BLOCK = 2
CLIP_PCT      = (1, 99)
TRAIN_FRAC    = 0.70
VAL_FRAC      = 0.15
UTM_EPSG      = "EPSG:32614"
TAG           = "v6_6mo"

os.makedirs(OUT_DIR, exist_ok=True)


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


def block_index(dt_series, months):
    """Integer block id — exact, no to_period() multiplier bug."""
    mn = dt_series.dt.year * 12 + (dt_series.dt.month - 1)
    return (mn // months).astype(np.int64)


def block_start(idx, months):
    total = idx * months
    return pd.Timestamp(year=total // 12, month=total % 12 + 1, day=1)


# ==========================================================
banner(f"STEP A  Combining CoastSat files   season = {SEASON_MONTHS} months")

if not os.path.isdir(COASTSAT_DIR):
    f = glob.glob(os.path.join(PROJECT_DIR, "**", "usa_TX_0015_timeseries"),
                  recursive=True)
    if not f:
        sys.exit(f"ERROR: folder not found: {COASTSAT_DIR}")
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

print(f"observations : {len(cs):,}   transects: {cs['transect_id'].nunique()}")


# ==========================================================
banner("STEP B  Seasonal block aggregation  (integer arithmetic)")

cs["bidx"] = block_index(cs["obs_date"], SEASON_MONTHS)

within = cs.groupby(["transect_id", "bidx"])["chainage"].std().dropna()
noise_sd = float(within.median()) if len(within) else float("nan")

blk = (cs.groupby(["transect_id", "bidx"])
         .agg(chainage=("chainage", "mean"), n_obs=("chainage", "size"))
         .reset_index())

n_all = len(blk)
blk = blk[blk["n_obs"] >= MIN_OBS_BLOCK].reset_index(drop=True)

print(f"blocks total        : {n_all:,}")
print(f"blocks kept         : {len(blk):,}")
print(f"obs per block       : {blk['n_obs'].mean():.2f}")
print(f"noise per obs       : {noise_sd:.2f} m")
print(f"noise on block mean : {noise_sd / np.sqrt(blk['n_obs'].mean()):.2f} m")
print()
print(f"SANITY CHECK — obs/block should be ~9–10 for 6-month blocks")
obs = blk['n_obs'].mean()
if obs < 5:
    print("WARNING: obs/block still looks too low — bug may remain")
else:
    print(f"OK: {obs:.1f} obs/block — aggregation is working")


# ==========================================================
banner("STEP C  ERA5 block features")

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

# shore orientation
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
shore_az     = np.degrees(np.arctan2(1.0, 1.0 / slope)) % 180.0
shore_normal = (shore_az - 90.0) % 360.0
dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
t["alongshore_norm"] = dist / dist.max()
t[["transect_id", "alongshore_norm"]].to_csv(
    os.path.join(OUT_DIR, "transect_alongshore.csv"), index=False)

print(f"shore orientation : {shore_az:.1f} deg")
print(f"shore normal      : {shore_normal:.1f} deg")
print(f"shoreline length  : {dist.max()/1000:.2f} km")

# physics features
theta = np.radians(((era["Dir"] - shore_normal + 180) % 360) - 180)
era["E"]     = era["Hs"] ** 2
era["P"]     = era["Hs"] ** 2 * era["Tp"]
era["Qs"]    = era["Hs"] ** 2.5 * np.sin(2 * theta)
era["costh"] = np.cos(theta)

wav = (era.groupby("dates")[["Hs", "Tp", "E", "P", "Qs", "costh"]]
          .mean().sort_index().reset_index())
wav["bidx"] = block_index(wav["dates"], SEASON_MONTHS)

n_era_per = wav.groupby("bidx").size()
print(f"\nERA5 months per block : {n_era_per.mean():.2f}  (should be ~{SEASON_MONTHS})")
if abs(n_era_per.mean() - SEASON_MONTHS) > 0.5:
    print("WARNING: ERA5 aggregation looks wrong")
else:
    print("OK: ERA5 months per block is correct")

agg = wav.groupby("bidx").agg(
    Hs_mean=("Hs",    "mean"),
    Hs_max =("Hs",    "max"),
    Hs_std =("Hs",    "std"),
    Tp_mean=("Tp",    "mean"),
    E_mean =("E",     "mean"),
    E_max  =("E",     "max"),
    P_mean =("P",     "mean"),
    Qs_mean=("Qs",    "mean"),
    Qs_max =("Qs",    "max"),
    Qs_min =("Qs",    "min"),
    costh_mean=("costh","mean"),
)
agg["Hs_std"] = agg["Hs_std"].fillna(0.0)

spread = float((agg["Hs_max"] - agg["Hs_mean"]).abs().mean())
print(f"\nmean |Hs_max - Hs_mean| : {spread:.4f} m")
if spread < 1e-6:
    print("WARNING: Hs_max == Hs_mean — storm features carry nothing")
else:
    print("OK: storm features carry real information")

# seasonal encoding from block start month
agg["mo_sin"] = np.sin(2 * np.pi * ((agg.index * SEASON_MONTHS) % 12) / 12)
agg["mo_cos"] = np.cos(2 * np.pi * ((agg.index * SEASON_MONTHS) % 12) / 12)

for lag in (1, 2):
    for c in ("E_mean", "Qs_mean", "Hs_max"):
        agg[f"{c}_l{lag}"] = agg[c].shift(lag)
agg = agg.dropna()

const = [c for c in agg.columns if agg[c].std() < 1e-9]
if const:
    print(f"dropping constant columns: {const}")
    agg = agg.drop(columns=const)

WAVE_FEATS = list(agg.columns)
print(f"wave features per block : {len(WAVE_FEATS)}")


# ==========================================================
banner("STEP D  Building sequences")

blk = blk.merge(t[["transect_id", "alongshore_norm"]],
                on="transect_id", how="left")
blk = blk.sort_values(["transect_id", "bidx"]).reset_index(drop=True)

pos_of = {b: i for i, b in enumerate(agg.index)}
A = agg.values.astype(np.float32)

X_list, y_list, meta = [], [], []
skip_gap = skip_hist = 0

for tid, g in blk.groupby("transect_id", sort=False):
    g = g.sort_values("bidx").reset_index(drop=True)
    bi     = g["bidx"].values
    ch     = g["chainage"].values
    nb     = g["n_obs"].values
    ashore = float(g["alongshore_norm"].iloc[0])

    for i in range(1, len(g)):
        if bi[i] - bi[i - 1] != 1:          # exact adjacency
            skip_gap += 1
            continue
        p = pos_of.get(bi[i])
        if p is None or p < LOOKBACK - 1:
            skip_hist += 1
            continue
        seq = A[p - LOOKBACK + 1: p + 1, :]
        if seq.shape[0] != LOOKBACK:
            skip_hist += 1
            continue

        col = np.full((LOOKBACK, 1), ashore, dtype=np.float32)
        X_list.append(np.hstack([seq, col]))
        y_list.append(ch[i] - ch[i - 1])
        meta.append({
            "transect_id": tid,
            "block": block_start(int(bi[i]), SEASON_MONTHS),
            "S_prev": float(ch[i - 1]),
            "S_true": float(ch[i]),
            "gap_months": float(SEASON_MONTHS),
            "n_obs": int(nb[i]),
        })

FEATURES = WAVE_FEATS + ["alongshore_norm"]
X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.float32)
meta_df = pd.DataFrame(meta).reset_index(drop=True)

kept_pct = 100 * len(X) / max(len(X) + skip_gap, 1)
print(f"sequences        : {len(X):,}")
print(f"skipped (gap)    : {skip_gap:,}")
print(f"skipped (history): {skip_hist:,}")
print(f"kept             : {kept_pct:.1f}%  (should be >80%)")
print(f"X shape          : {X.shape}")

if kept_pct < 50:
    print("WARNING: too many pairs skipped. Set MIN_OBS_BLOCK = 1 and retry.")
if len(X) < 500:
    sys.exit("ERROR: too few sequences.")

lo, hi = np.percentile(y, CLIP_PCT)
y = np.clip(y, lo, hi)
print(f"\ndS mean / std : {y.mean():.2f} / {y.std():.2f} m")
print(f"dS range      : {y.min():.1f} .. {y.max():.1f} m")

if y.std() < 1e-6:
    sys.exit("ERROR: target has zero variance — check data.")


# ==========================================================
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
print(f"dS train mean / std : {Y_MEAN:.3f} / {Y_STD:.3f} m")


# ==========================================================
banner("NAIVE BASELINES  (metres, test set)")

y_te   = y[te]
mae_p  = float(np.mean(np.abs(y_te)))
rmse_p = float(np.sqrt(np.mean(y_te ** 2)))
print(f"persistence (dS=0)  MAE {mae_p:7.2f} m   RMSE {rmse_p:7.2f} m")
print(f"train mean          MAE {float(np.mean(np.abs(y_te - Y_MEAN))):7.2f} m")
print(f"\nnoise floor on a block difference : "
      f"{noise_sd * np.sqrt(2 / blk['n_obs'].mean()):.2f} m")
print("Expected reachable skill ~ +0.17 (from ridge probe on transect 0001)")


# ==========================================================
banner("SAVING")

np.savez_compressed(
    os.path.join(OUT_DIR, f"lstm_sequences_{TAG}.npz"),
    X_train=Xs[tr], y_train=ys[tr],
    X_val=Xs[va],   y_val=ys[va],
    X_test=Xs[te],  y_test=ys[te],
    S_prev_test=meta_df.loc[te, "S_prev"].values.astype(np.float32),
    S_true_test=meta_df.loc[te, "S_true"].values.astype(np.float32),
    gap_test=meta_df.loc[te, "gap_months"].values.astype(np.float32),
    feature_names=np.array(FEATURES, dtype=object),
)

with open(os.path.join(OUT_DIR, f"scaler_X_{TAG}.pkl"), "wb") as f:
    pickle.dump(scaler, f)

with open(os.path.join(OUT_DIR, f"target_scale_{TAG}.json"), "w") as f:
    json.dump({
        "dS_mean_m": Y_MEAN,
        "dS_std_m":  Y_STD,
        "season_months": SEASON_MONTHS,
        "lookback": LOOKBACK,
        "features": FEATURES,
        "n_features": len(FEATURES),
        "obs_per_block": float(blk["n_obs"].mean()),
        "shore_azimuth_deg": float(shore_az),
        "shore_normal_deg": float(shore_normal),
        "measurement_noise_m": noise_sd,
        "baseline_persistence_mae_m": mae_p,
        "baseline_persistence_rmse_m": rmse_p,
    }, f, indent=2)

meta_df.to_csv(os.path.join(OUT_DIR, f"sequence_metadata_{TAG}.csv"),
               index=False)

print(f"  lstm_sequences_{TAG}.npz")
print(f"  scaler_X_{TAG}.pkl")
print(f"  target_scale_{TAG}.json")
print(f"  sequence_metadata_{TAG}.csv")

banner("NEXT")
print("In train_lstm_v4.py set the two load paths to:")
print(f'    "lstm_sequences_{TAG}.npz"')
print(f'    "target_scale_{TAG}.json"')
print("then:  python train_lstm_v4.py")