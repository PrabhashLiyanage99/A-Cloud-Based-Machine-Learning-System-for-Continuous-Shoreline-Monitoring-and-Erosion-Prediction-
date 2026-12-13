"""
combine_and_prepare_v7.py
===========================================================
DAILY ERA5 VERSION

WHAT CHANGED FROM v6
--------------------
1  READS DAILY ERA5
   Source is output/ALL_transects_era5_DAILY_combined.csv,
   produced by verify_and_map_daily_era5.py, not the monthly
   master file.

   Why this matters, measured on your own data:

       monthly Hs range        0.45 - 1.04 m
       daily   Hs_max          up to 3.04 m
       days with Hs_max > 2 m  226

   Monthly averaging flattened every storm. Dean equilibrium
   failed (R2 = 0.0027) precisely because (Eeq - E) had no
   dynamic range left. The storms are back.

2  REAL STORM STATISTICS PER BLOCK
   In v6 a 3-month block held 3 monthly rows, so Hs_max was the
   max of 3 already-averaged values -- barely distinct from the
   mean. Here a 3-month block holds about 90 DAILY rows, so
   Hs_max is a true storm peak and Hs_std is real within-block
   variability. New: Hs_p95, storm_days, E_max, Qs_max, Qs_min.

3  BLOCK INDEXING BUG FIXED
   v6 used to_period(f"{SEASON_MONTHS}M"). pandas silently
   ignores the multiplier on the "M" alias, so 3M and 6M both
   produced MONTHLY periods -- your v5/v6 runs gave identical
   block counts for both settings, which is the proof. Blocks
   are now indexed by integer arithmetic:

       month_no  = year*12 + (month-1)
       block_idx = month_no // SEASON_MONTHS

   Adjacency is an exact integer test, no day-count rounding.

4  PER-TRANSECT SHORE ORIENTATION
   v6 used ONE global shore azimuth (25.8 deg) for all 393
   transects, which made Qs a single number and dQs/dx exactly
   zero. This reads the per-transect local shore normal from
   transect_geometry.csv when present (34.5 deg of real
   curvature, spatial coherence 0.98), so wave incidence angle
   differs between transects.

   NOTE: the daily download has only 2 ERA5 grid points for all
   393 transects. Daily data fixes TIME resolution, not SPATIAL
   resolution. Per-transect discrimination still comes from
   geometry, exactly as before.

HONEST CAVEAT
-------------
Restoring the Hs range makes the physics worth RE-TESTING. It
does not guarantee Dean equilibrium will now fit. Run
calibrate_dean_v6.py against this output and read the verdict
before assuming anything.

Run:
    cd /d "D:\\Shoeline Research"
    python combine_and_prepare_v7.py        # SEASON_MONTHS = 3
    (then set SEASON_MONTHS = 6 and run again)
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
OUT_DIR      = os.path.join(PROJECT_DIR, "output")

ERA5_DAILY   = os.path.join(OUT_DIR, "ALL_transects_era5_DAILY_combined.csv")
ERA5_MONTHLY = os.path.join(DATA_DIR, "ALL_transects_era5_combined_FINAL.csv")
GEOMETRY_CSV = os.path.join(OUT_DIR, "transect_geometry.csv")

SEASON_MONTHS = 6        # <<< run 3 first, then 6
LOOKBACK      = 4        # blocks of history
MIN_OBS_BLOCK = 2        # satellite fixes needed per block
STORM_THRESH  = 2.0      # metres, for the storm_days counter
CLIP_PCT      = (1, 99)
TRAIN_FRAC    = 0.70
VAL_FRAC      = 0.15
UTM_EPSG      = "EPSG:32614"

TAG = f"v7_{SEASON_MONTHS}mo"
os.makedirs(OUT_DIR, exist_ok=True)


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


def block_index(dt, months):
    """Integer block id. Exact -- avoids the to_period multiplier bug."""
    return ((dt.dt.year * 12 + (dt.dt.month - 1)) // months).astype(np.int64)


def block_start(idx, months):
    total = int(idx) * months
    return pd.Timestamp(year=total // 12, month=total % 12 + 1, day=1)


# ==========================================================
banner(f"STEP A  CoastSat shoreline   season = {SEASON_MONTHS} months")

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

cs[["transect_id", "obs_date", "chainage"]].to_csv(
    os.path.join(OUT_DIR, "ALL_transects_chainage_combined.csv"), index=False)

print(f"observations : {len(cs):,}   transects: {cs['transect_id'].nunique()}")


# ==========================================================
banner("STEP B  Shoreline blocks")

cs["bidx"] = block_index(cs["obs_date"], SEASON_MONTHS)

within = cs.groupby(["transect_id", "bidx"])["chainage"].std().dropna()
noise_sd = float(within.median()) if len(within) else float("nan")

blk = (cs.groupby(["transect_id", "bidx"])
         .agg(chainage=("chainage", "mean"), n_obs=("chainage", "size"))
         .reset_index())
n_all = len(blk)
blk = blk[blk["n_obs"] >= MIN_OBS_BLOCK].reset_index(drop=True)

obs_per = float(blk["n_obs"].mean())
print(f"blocks total        : {n_all:,}")
print(f"blocks kept         : {len(blk):,}  (>= {MIN_OBS_BLOCK} obs)")
print(f"obs per block       : {obs_per:.2f}")
print(f"noise per obs       : {noise_sd:.2f} m")
print(f"noise on block mean : {noise_sd/np.sqrt(obs_per):.2f} m")
print(f"\nSANITY: obs/block must scale with SEASON_MONTHS.")
print(f"  season 3 -> about 4-5    season 6 -> about 9-10")
if obs_per < 3:
    print("  WARNING: too low, block aggregation may be wrong")


# ==========================================================
banner("STEP C  Per-transect shore geometry")

geom = None
if os.path.exists(GEOMETRY_CSV):
    g0 = pd.read_csv(GEOMETRY_CSV)
    if {"transect_id", "shore_normal", "alongshore_norm"}.issubset(g0.columns):
        geom = g0
        print(f"using transect_geometry.csv  ({len(geom)} transects)")
        print(f"  shore_normal spread : "
              f"{geom['shore_normal'].max()-geom['shore_normal'].min():.1f} deg")
        print("  -> wave incidence angle differs per transect")
    else:
        print("transect_geometry.csv missing columns, recomputing")

if geom is None:
    print("computing geometry from ERA5 transect coordinates")
    if not os.path.exists(ERA5_MONTHLY):
        h = [p for p in glob.glob(os.path.join(PROJECT_DIR, "**",
             "ALL_transects_era5_combined_FINAL.csv"), recursive=True)
             if "venv" not in p.lower()]
        if not h:
            sys.exit("ERROR: need transect_geometry.csv or the monthly ERA5 csv")
        ERA5_MONTHLY = h[0]

    mon = pd.read_csv(ERA5_MONTHLY, usecols=["transect_id",
                                             "shoreline_cross_lat",
                                             "shoreline_cross_lon"])
    g = mon.groupby("transect_id").first().reset_index()
    g["num"] = g["transect_id"].str.extract(r"(\d+)$").astype(int)
    g = g.sort_values("num").reset_index(drop=True)

    try:
        from pyproj import Transformer
        tf = Transformer.from_crs("EPSG:4326", UTM_EPSG, always_xy=True)
        xs, ys = tf.transform(g["shoreline_cross_lon"].values,
                              g["shoreline_cross_lat"].values)
    except ImportError:
        lat0 = np.radians(g["shoreline_cross_lat"].mean())
        xs = g["shoreline_cross_lon"].values * 111320.0 * np.cos(lat0)
        ys = g["shoreline_cross_lat"].values * 110540.0

    ang = np.arctan2(np.gradient(ys), np.gradient(xs))
    w = 10
    k = np.ones(2 * w + 1) / (2 * w + 1)
    ss = np.convolve(np.sin(2 * ang), k, mode="same")
    cc = np.convolve(np.cos(2 * ang), k, mode="same")
    az = np.degrees(np.unwrap(0.5 * np.arctan2(ss, cc)))

    dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
    geom = pd.DataFrame({
        "transect_id": g["transect_id"],
        "shore_normal": az - 90.0,
        "alongshore_norm": dist / dist.max(),
    })
    print(f"  shoreline length    : {dist.max()/1000:.2f} km")
    print(f"  shore_normal spread : {az.max()-az.min():.1f} deg")

geom = geom[["transect_id", "shore_normal", "alongshore_norm"]].copy()


# ==========================================================
banner("STEP D  Daily ERA5 -> block features")

if not os.path.exists(ERA5_DAILY):
    sys.exit(f"ERROR: {ERA5_DAILY} not found.\n"
             f"Run verify_and_map_daily_era5.py first.")

era = pd.read_csv(ERA5_DAILY)
era["date"] = pd.to_datetime(era["date"], errors="coerce")
era = era.dropna(subset=["date", "Hs_max", "Hs_mean", "Tp_mean", "Dir_mean"])

print(f"daily rows   : {len(era):,}")
print(f"transects    : {era['transect_id'].nunique()}")
print(f"date range   : {era['date'].min().date()} -> {era['date'].max().date()}")
print(f"Hs_max range : {era['Hs_max'].min():.2f} .. {era['Hs_max'].max():.2f} m")
print(f"days > {STORM_THRESH} m  : {(era['Hs_max'] > STORM_THRESH).sum():,}")

if "wind_speed" not in era.columns:
    era["wind_speed"] = 0.0
if "wind_dir" not in era.columns:
    era["wind_dir"] = 0.0

era["grid"] = (era["lat_grid"].round(2).astype(str) + "_"
               + era["lon_grid"].round(2).astype(str))
era["bidx"] = block_index(era["date"], SEASON_MONTHS)

gmap = era.groupby("transect_id")["grid"].first().rename("grid").reset_index()
print(f"unique grid series : {era['grid'].nunique()}  "
      f"(for {len(gmap)} transects)")

daily = (era.drop_duplicates(subset=["grid", "date"])
            [["grid", "date", "bidx", "Hs_max", "Hs_mean",
              "Tp_mean", "Dir_mean", "wind_speed"]]
            .reset_index(drop=True))
print(f"unique daily records: {len(daily):,}")

days_per = daily.groupby(["grid", "bidx"]).size()
exp_days = SEASON_MONTHS * 30.4
print(f"\ndays per block : {days_per.mean():.1f}  (expect about {exp_days:.0f})")
if days_per.mean() < exp_days * 0.6:
    print("WARNING: fewer daily records per block than expected")
else:
    print("OK: full daily coverage within each block")

daily["E"] = daily["Hs_mean"] ** 2
daily["E_pk"] = daily["Hs_max"] ** 2
daily["P"] = daily["Hs_mean"] ** 2 * daily["Tp_mean"]
daily["storm"] = (daily["Hs_max"] > STORM_THRESH).astype(float)

base = daily.groupby(["grid", "bidx"]).agg(
    Hs_mean=("Hs_mean", "mean"),
    Hs_max=("Hs_max", "max"),
    Hs_std=("Hs_mean", "std"),
    Hs_p95=("Hs_max", lambda s: s.quantile(0.95)),
    storm_days=("storm", "sum"),
    Tp_mean=("Tp_mean", "mean"),
    E_mean=("E", "mean"),
    E_max=("E_pk", "max"),
    P_mean=("P", "mean"),
    wind_mean=("wind_speed", "mean"),
    wind_max=("wind_speed", "max"),
).reset_index()
base["Hs_std"] = base["Hs_std"].fillna(0.0)

spread = float((base["Hs_max"] - base["Hs_mean"]).abs().mean())
print(f"\nmean |Hs_max - Hs_mean| : {spread:.4f} m")
if spread < 0.05:
    print("WARNING: storm peaks not distinct from the mean")
else:
    print("OK: storm peaks are real and distinct (this failed in v6)")
print(f"storm days per block    : {base['storm_days'].mean():.2f}")

print("\ncomputing per-transect wave angle terms...")
d2 = daily.merge(gmap, on="grid")
d2 = d2.merge(geom[["transect_id", "shore_normal"]], on="transect_id")

th = np.radians(((d2["Dir_mean"] - d2["shore_normal"] + 180) % 360) - 180)
d2["Qs"] = d2["Hs_mean"] ** 2.5 * np.sin(2 * th)
d2["Qs_pk"] = d2["Hs_max"] ** 2.5 * np.sin(2 * th)
d2["costh"] = np.cos(th)

dirfeat = d2.groupby(["transect_id", "bidx"]).agg(
    Qs_mean=("Qs", "mean"),
    Qs_max=("Qs_pk", "max"),
    Qs_min=("Qs_pk", "min"),
    costh_mean=("costh", "mean"),
).reset_index()

one = dirfeat[dirfeat["bidx"] == dirfeat["bidx"].iloc[0]]
print(f"  Qs_mean spread across transects in one block: "
      f"{one['Qs_mean'].std():.5f}")
print("  (v6 used one global shore angle, so this was exactly 0)")

feat = blk[["transect_id", "bidx"]].merge(gmap, on="transect_id", how="left")
feat = feat.merge(base, on=["grid", "bidx"], how="left")
feat = feat.merge(dirfeat, on=["transect_id", "bidx"], how="left")
feat = feat.drop(columns=["grid"])

mo = (feat["bidx"] * SEASON_MONTHS) % 12
feat["mo_sin"] = np.sin(2 * np.pi * mo / 12)
feat["mo_cos"] = np.cos(2 * np.pi * mo / 12)

feat = feat.sort_values(["transect_id", "bidx"]).reset_index(drop=True)
for lag in (1, 2):
    for c in ("E_mean", "E_max", "Qs_mean", "Hs_max"):
        feat[f"{c}_l{lag}"] = feat.groupby("transect_id")[c].shift(lag)

feat = feat.merge(geom, on="transect_id", how="left")
feat = feat.dropna().reset_index(drop=True)

DROP = {"transect_id", "bidx"}
const = [c for c in feat.columns if c not in DROP and feat[c].std() < 1e-9]
if const:
    print(f"dropping constant columns: {const}")
    feat = feat.drop(columns=const)

FEATURES = [c for c in feat.columns if c not in DROP]
print(f"\nfeatures per block : {len(FEATURES)}")
print(f"  {', '.join(FEATURES)}")


# ==========================================================
banner("STEP E  Building sequences")

blk = blk.merge(feat, on=["transect_id", "bidx"], how="inner")
blk = blk.sort_values(["transect_id", "bidx"]).reset_index(drop=True)
print(f"blocks with full features : {len(blk):,}")

X_list, y_list, meta = [], [], []
skip_gap = skip_hist = 0

for tid, g in blk.groupby("transect_id", sort=False):
    g = g.sort_values("bidx").reset_index(drop=True)
    bi = g["bidx"].values
    ch = g["chainage"].values
    nb = g["n_obs"].values
    A = g[FEATURES].values.astype(np.float32)

    for i in range(LOOKBACK - 1, len(g)):
        if i == 0 or bi[i] - bi[i - 1] != 1:
            skip_gap += 1
            continue
        win = bi[i - LOOKBACK + 1: i + 1]
        if len(win) != LOOKBACK or (np.diff(win) != 1).any():
            skip_hist += 1
            continue

        X_list.append(A[i - LOOKBACK + 1: i + 1, :])
        y_list.append(ch[i] - ch[i - 1])
        meta.append({
            "transect_id": tid,
            "block": block_start(bi[i], SEASON_MONTHS),
            "S_prev": float(ch[i - 1]),
            "S_true": float(ch[i]),
            "gap_months": float(SEASON_MONTHS),
            "n_obs": int(nb[i]),
        })

X = np.asarray(X_list, dtype=np.float32)
y = np.asarray(y_list, dtype=np.float32)
meta_df = pd.DataFrame(meta).reset_index(drop=True)

kept = 100 * len(X) / max(len(X) + skip_gap + skip_hist, 1)
print(f"sequences        : {len(X):,}")
print(f"skipped (gap)    : {skip_gap:,}")
print(f"skipped (history): {skip_hist:,}")
print(f"kept             : {kept:.1f}%")
print(f"X shape          : {X.shape}")

if len(X) < 500:
    sys.exit("ERROR: too few sequences. Try MIN_OBS_BLOCK = 1.")

lo, hi = np.percentile(y, CLIP_PCT)
y = np.clip(y, lo, hi)
print(f"\ndS mean / std : {y.mean():.2f} / {y.std():.2f} m")
print(f"dS range      : {y.min():.1f} .. {y.max():.1f} m")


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

y_te = y[te]
mae_p  = float(np.mean(np.abs(y_te)))
rmse_p = float(np.sqrt(np.mean(y_te ** 2)))
print(f"persistence (dS=0)  MAE {mae_p:7.2f} m   RMSE {rmse_p:7.2f} m")
print(f"train mean          MAE {float(np.mean(np.abs(y_te - Y_MEAN))):7.2f} m")
print(f"\nnoise floor on a block difference : "
      f"{noise_sd*np.sqrt(2/obs_per):.2f} m")
print("v6 monthly-ERA5 result at 3 months : skill +0.240")
print("Beat that and the daily download was worth it.")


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
        "dS_std_m": Y_STD,
        "season_months": SEASON_MONTHS,
        "lookback": LOOKBACK,
        "features": FEATURES,
        "n_features": len(FEATURES),
        "obs_per_block": obs_per,
        "days_per_block": float(days_per.mean()),
        "measurement_noise_m": noise_sd,
        "hs_max_observed_m": float(era["Hs_max"].max()),
        "storm_days_total": int((era["Hs_max"] > STORM_THRESH).sum()),
        "baseline_persistence_mae_m": mae_p,
        "baseline_persistence_rmse_m": rmse_p,
        "source": "daily ERA5",
    }, f, indent=2)

meta_df.to_csv(os.path.join(OUT_DIR, f"sequence_metadata_{TAG}.csv"),
               index=False)

print(f"  lstm_sequences_{TAG}.npz")
print(f"  scaler_X_{TAG}.pkl")
print(f"  target_scale_{TAG}.json")
print(f"  sequence_metadata_{TAG}.csv")


banner("NEXT")
print("1  set SEASON_MONTHS = 6 and run this again")
print("2  train:  in train_lstm_v4.py set the two load paths to")
print(f'       "lstm_sequences_{TAG}.npz"')
print(f'       "target_scale_{TAG}.json"')
print("   then:  python train_lstm_v4.py")
print(f"3  re-test physics: point calibrate_dean_v6.py at TAG = '{TAG}'")
print("   The Hs range is restored, so the verdict may flip to GO.")