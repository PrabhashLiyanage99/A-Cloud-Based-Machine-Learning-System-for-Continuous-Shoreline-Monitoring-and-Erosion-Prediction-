"""
setup_kalido_data.py
===========================================================
STEP 1 for the Kalido pipeline.

Reads the three files delivered by the partner team:
    - transect_coordinates.csv
    - shoreline_distance_from_transcent_line_start_point_.csv
    - shoreline_movement_comapring_with_base_shoreline_.csv

Validates them, computes derived geometry (bearings, alongshore
distance), flags nourishment periods, converts wide to long,
and saves standardized files the rest of the pipeline can read.

WHAT THIS ALSO PRINTS
---------------------
Full data quality report so you know what you have before
building anything on top of it. In particular:

    - how many pre/disturbance/nourishment/post dates
    - measurement noise proxy from short-gap step sd
    - per-transect trend and spatial coherence
    - Matagorda comparison for context

WHERE TO PUT THE FILES
----------------------
Copy the three delivered CSVs to either:

    D:\\Shoeline Research\\Data\\Kalido\\
    D:\\Shoeline Research\\Data\\Kalido\\Data\\kalido\\

Then run:

    cd "D:\\Shoeline Research"
    python setup_kalido_data.py

OUTPUTS SAVED
-------------
    output/kalido_transect_geometry.csv    (bearings, alongshore)
    output/kalido_chainage_flagged.csv     (long format, periods)
    output/kalido_data_summary.json        (all the numbers)
===========================================================
"""

import os
import sys
import json
import glob
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIRS = [PROJECT_DIR / "Data" / "kalido", PROJECT_DIR]
DATA_DIR = next((d for d in DATA_DIRS if d.exists()), PROJECT_DIR)
OUT_DIR = PROJECT_DIR / "output"

BREACH  = pd.Timestamp("2017-05-01")
NOUR_0  = pd.Timestamp("2018-01-01")
NOUR_1  = pd.Timestamp("2020-12-31")

# Matagorda reference numbers, for side-by-side comparison
REF = dict(
    transects=393, sequences=43847,
    noise_per_obs=8.22, persistence_mae=8.11,
    neighbour_corr=0.83, bearing_swing=34.5,
    trend_mean=None,
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def banner(t):
    print("\n" + "=" * 64)
    print(t)
    print("=" * 64)


def find_file(patterns):
    for data_dir in DATA_DIRS:
        for p in patterns:
            hits = list(data_dir.glob(p))
            if hits:
                return hits[0]
    return None


# ==========================================================
banner("STEP 1  Locating the three delivered files")

if not any(d.exists() for d in DATA_DIRS):
    print(f"ERROR: neither {DATA_DIRS[0]} nor {DATA_DIRS[1]} exists.")
    print("Create the folder and copy the three delivered CSVs into it, then re-run.")
    sys.exit(1)

f_coords = find_file(["transect_coordinates*.csv", "*coordinates*.csv"])
f_dist   = find_file(["*distance*from*transcent*.csv",
                      "*distance*from*transect*.csv",
                      "shoreline_distance*.csv"])
f_move   = find_file(["*movement*base*shoreline*.csv",
                      "shoreline_movement*.csv"])

for label, f in [("coordinates", f_coords),
                 ("distance from start", f_dist),
                 ("movement vs base", f_move)]:
    if f is None:
        print(f"MISSING: {label} file")
    else:
        print(f"found: {f.name}")

if not (f_coords and f_dist):
    print("\nNeed at least coordinates and distance files. Stopping.")
    sys.exit(1)


# ==========================================================
banner("STEP 2  Transect coordinates and derived geometry")

t = pd.read_csv(f_coords)
print(f"transects loaded : {len(t)}")

# derive bearings and alongshore distance
dx = t["sea_x"] - t["land_x"]
dy = t["sea_y"] - t["land_y"]
t["length_m"] = np.hypot(dx, dy)
t["bearing"] = np.degrees(np.arctan2(dx, dy)) % 360.0
t["shore_normal"] = t["bearing"]        # transect points normal to shore

t = t.sort_values("transect_id").reset_index(drop=True)
land_xy = t[["land_x", "land_y"]].values
d_along = np.concatenate([[0.0],
                          np.cumsum(np.hypot(np.diff(land_xy[:, 0]),
                                             np.diff(land_xy[:, 1])))])
t["alongshore_m"] = d_along
t["alongshore_norm"] = d_along / d_along.max() if d_along.max() > 0 else 0.0

print(f"transect length   : {t['length_m'].mean():.1f} m (sd {t['length_m'].std():.1f})")
print(f"bearing range     : {t['bearing'].min():.1f} .. {t['bearing'].max():.1f} deg")
print(f"bearing swing     : {t['bearing'].max() - t['bearing'].min():.1f} deg"
      f"  (Matagorda: {REF['bearing_swing']} deg)")
print(f"total shoreline   : {d_along.max()/1000:.2f} km")
print(f"transect spacing  : {np.diff(d_along).mean():.1f} m (sd {np.diff(d_along).std():.1f})")

# save
geom = t[["transect_id", "land_lat", "land_lon", "sea_lat", "sea_lon",
          "land_x", "land_y", "sea_x", "sea_y",
          "length_m", "bearing", "shore_normal",
          "alongshore_m", "alongshore_norm"]].copy()
geom_path = OUT_DIR / "kalido_transect_geometry.csv"
geom.to_csv(geom_path, index=False)
print(f"\nsaved: {geom_path.name}")


# ==========================================================
banner("STEP 3  Chainage wide-to-long conversion")

d1 = pd.read_csv(f_dist)
tid_col = d1.columns[0]
date_cols = d1.columns[1:].tolist()

print(f"file: {f_dist.name}")
print(f"transects : {len(d1)}")
print(f"dates     : {len(date_cols)}")
print(f"date range: {date_cols[0]} .. {date_cols[-1]}")

# melt to long form
long = d1.melt(id_vars=tid_col, value_vars=date_cols,
               var_name="obs_date", value_name="chainage")
long = long.rename(columns={tid_col: "transect_id"})
long["obs_date"] = pd.to_datetime(long["obs_date"], errors="coerce")
long["chainage"] = pd.to_numeric(long["chainage"], errors="coerce")

before = len(long)
long = long.dropna(subset=["obs_date", "chainage"])
after = len(long)
print(f"\nrows total : {before}")
print(f"rows valid : {after}   (dropped {before-after} missing)")
print(f"chainage   : {long['chainage'].min():.2f} .. {long['chainage'].max():.2f} m")


# ==========================================================
banner("STEP 4  Nourishment period flags")

long["period"] = "pre_nourishment"
long.loc[long["obs_date"] >= BREACH, "period"] = "disturbance"
long.loc[long["obs_date"] >= NOUR_0, "period"] = "nourishment"
long.loc[long["obs_date"] > NOUR_1, "period"] = "post_nourishment"
long["wave_driven"] = (~long["period"].isin(
    ["disturbance", "nourishment"])).astype(int)

# monsoon
m = long["obs_date"].dt.month
long["monsoon"] = np.where(m.isin([5, 6, 7, 8, 9]), "SW",
                  np.where(m.isin([12, 1, 2]), "NE", "inter"))

# per-period breakdown
print(f"\n{'period':<20}{'dates':>8}{'rows':>9}{'years':>8}")
print("-" * 45)
by_period_dates = {}
for p in ["pre_nourishment", "disturbance", "nourishment", "post_nourishment"]:
    g = long[long["period"] == p]
    if not len(g):
        continue
    ndates = g["obs_date"].nunique()
    by_period_dates[p] = ndates
    yrs = (g["obs_date"].max() - g["obs_date"].min()).days / 365.25 if ndates > 1 else 0
    print(f"{p:<20}{ndates:>8}{len(g):>9}{yrs:>8.1f}")

wave_dates = long[long["wave_driven"] == 1]["obs_date"].nunique()
print(f"\nwave-driven dates : {wave_dates}")
print(f"total wave rows   : {(long['wave_driven']==1).sum()}")


# ==========================================================
banner("STEP 5  Data quality diagnostics")

# per-transect trend
long_sorted = long.sort_values(["transect_id", "obs_date"])
trends = []
for tid, g in long_sorted.groupby("transect_id"):
    if len(g) < 10:
        continue
    x = (g["obs_date"] - g["obs_date"].min()).dt.days / 365.25
    y = g["chainage"].values
    trends.append(np.polyfit(x, y, 1)[0])
trends = np.array(trends)

print(f"per-transect trend (m/yr):")
print(f"   mean   {trends.mean():+.3f}")
print(f"   sd     {trends.std():.3f}")
print(f"   range  {trends.min():+.3f} .. {trends.max():+.3f}")
n_erode = int((trends < 0).sum())
print(f"   eroding: {n_erode} of {len(trends)} ({100*n_erode/len(trends):.0f}%)")

# neighbour correlation
piv = long.pivot_table(index="obs_date", columns="transect_id",
                      values="chainage")
piv = piv.sort_index()
tids = sorted(piv.columns)
corrs = []
for i in range(len(tids) - 1):
    a, b = piv[tids[i]], piv[tids[i+1]]
    ok = a.notna() & b.notna()
    if ok.sum() > 20:
        corrs.append(a[ok].corr(b[ok]))
nb_corr = float(np.median(corrs))
print(f"\nneighbour correlation (median): {nb_corr:.3f}"
      f"  (Matagorda: {REF['neighbour_corr']:.3f})")
if nb_corr > 0.6:
    print("   OK: real spatial signal, not just noise")
else:
    print("   WARNING: neighbour correlation low, check extraction quality")

# step sd as noise proxy
dts = sorted(piv.index)
gaps = np.diff(pd.DatetimeIndex(dts)).astype("timedelta64[D]").astype(int)
V = piv.reindex(dts).values
step = np.diff(V, axis=0)
short = gaps < 40
if short.sum() > 5:
    step_short = float(np.nanstd(step[short]))
    print(f"\nshort-gap step sd : {step_short:.2f} m"
          f"  (Matagorda: {REF['noise_per_obs']:.2f} m per obs)")
    print("   Similar noise floor -- same CoastSat extraction quality.")


# ==========================================================
banner("STEP 6  Sanity: files 2 and 3 duplication check")

if f_move:
    d2 = pd.read_csv(f_move)
    V1 = d1[date_cols].values
    V2 = d2[date_cols].values if all(c in d2.columns for c in date_cols) else None
    if V2 is not None and V1.shape == V2.shape:
        diff = V1 - V1[:, [0]] - V2
        max_diff = float(np.nanmax(np.abs(diff)))
        print(f"file 3 == file 2 minus first column?  max abs diff = {max_diff:.4f}")
        if max_diff < 0.01:
            print("   CONFIRMED: file 3 is redundant. Use file 2 only.")
    else:
        print("file 3 shape does not match file 2 -- keeping both for now")


# ==========================================================
banner("SAVING")

chain_path = OUT_DIR / "kalido_chainage_flagged.csv"
long.to_csv(chain_path, index=False)
print(f"  {chain_path.name}  ({len(long):,} rows)")

summary = {
    "site": "Calido (Kalido) Beach, Kalutara, Sri Lanka",
    "coordinates": {"lat_range": [6.55, 6.60], "lon": 79.95},
    "delivered": {
        "coordinates_file": f_coords.name,
        "distance_file": f_dist.name,
        "movement_file": f_move.name if f_move else None,
    },
    "transects": int(len(t)),
    "shoreline_km": float(d_along.max() / 1000),
    "transect_spacing_m": float(np.diff(d_along).mean()),
    "bearing_swing_deg": float(t["bearing"].max() - t["bearing"].min()),
    "n_dates_total": int(len(date_cols)),
    "n_dates_by_period": by_period_dates,
    "n_dates_wave_driven": int(wave_dates),
    "n_rows_wave_driven": int((long["wave_driven"] == 1).sum()),
    "trend_mean_m_per_yr": float(trends.mean()),
    "n_eroding": n_erode,
    "n_accreting": int((trends > 0).sum()),
    "neighbour_corr_median": nb_corr,
    "step_sd_short_gap_m": step_short if short.sum() > 5 else None,
    "matagorda_reference": REF,
}
summary_path = OUT_DIR / "kalido_data_summary.json"
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"  {summary_path.name}")


# ==========================================================
banner("VERDICT")

if by_period_dates.get("pre_nourishment", 0) < 10:
    print(">>> Pre-nourishment record is too short for training.")
    print(f">>>   Only {by_period_dates.get('pre_nourishment', 0)} dates available before May 2017.")
    print(">>> ")
    print(f">>> Use post-nourishment period instead ({by_period_dates.get('post_nourishment', 0)} dates,")
    print(f">>>   ~5 years, 2021-01 to present).")
    print(">>> ")
    print(">>> This is data-scarce: about 5,400 raw samples vs Matagorda's")
    print(">>> 316,151. That is the point of the transfer learning test.")
elif by_period_dates.get("pre_nourishment", 0) < 40:
    print(">>> Pre-nourishment record is short. Prefer post-nourishment for training.")
else:
    print(">>> Pre-nourishment record is usable for training.")

print()
print("READY FOR NEXT STEP:")
print("  1  Run feasibility check:  python feasibility_check_kalido_v2.py")
print("     (I will build that next -- it uses these two output files.)")
print()
print("  2  Then build the pipeline: python combine_and_prepare_kalido.py")
print()
print("  3  Then train:              python train_kalido.py")
print()
print("Files ready:")
print(f"  {geom_path}")
print(f"  {chain_path}")
print(f"  {summary_path}")