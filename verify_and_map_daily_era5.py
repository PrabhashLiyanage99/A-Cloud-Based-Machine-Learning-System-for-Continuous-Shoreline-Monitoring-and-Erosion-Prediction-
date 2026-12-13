"""
verify_and_map_daily_era5.py
===========================================================
The daily download produced 2 ERA5 grid points:
    lat28.5_lon-96.0   and   lat28.5_lon-96.25

That is CORRECT, not a bug. Every one of your 393 transects
rounds to one of these two 0.25-degree grid cells, because the
whole 19 km shoreline sits inside roughly one ERA5 cell. The
download script de-duplicated the grid points so it fetched 2
requests instead of 393 identical ones.

This script does three things:
  1  CONFIRMS every transect maps to one of the 2 grid points
  2  MAPS the daily data back out to all 393 transects
  3  CONFIRMS the Hs dynamic range is restored (the whole point
     of switching to daily) -- monthly was 0.45-1.04 m, daily
     Hs_max should now reach 3 m+

Output:
    ALL_transects_era5_DAILY_combined.csv
        transect_id, date, Hs_max, Hs_mean, Tp_mean,
        Dir_mean, wind_speed, wind_dir, lat_grid, lon_grid

Run:
    cd /d "D:\\Shoeline Research"
    python verify_and_map_daily_era5.py
===========================================================
"""

import os
import sys
import glob

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(PROJECT_DIR, "Data")
DAILY_DIR   = os.path.join(DATA_DIR, "era5_daily")
ERA5_MONTHLY = os.path.join(DATA_DIR, "ALL_transects_era5_combined_FINAL.csv")
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

GRID_RES = 0.25

os.makedirs(OUT_DIR, exist_ok=True)


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


def round_grid(v, res=GRID_RES):
    return np.round(v / res) * res


# ==========================================================
banner("STEP 1  Transect -> grid point assignment")

if not os.path.exists(ERA5_MONTHLY):
    h = [p for p in glob.glob(os.path.join(PROJECT_DIR, "**",
         "ALL_transects_era5_combined_FINAL.csv"), recursive=True)
         if "venv" not in p.lower()]
    if not h:
        sys.exit("ERROR: monthly ERA5 csv not found (needed for transect coords)")
    ERA5_MONTHLY = h[0]

mon = pd.read_csv(ERA5_MONTHLY)
t = mon.groupby("transect_id")[["shoreline_cross_lat",
                                "shoreline_cross_lon"]].first().reset_index()
t["num"] = t["transect_id"].str.extract(r"(\d+)$").astype(int)
t = t.sort_values("num").reset_index(drop=True)

t["lat_grid"] = round_grid(t["shoreline_cross_lat"])
t["lon_grid"] = round_grid(t["shoreline_cross_lon"])
t["grid_id"] = ("lat" + t["lat_grid"].astype(str)
                + "_lon" + t["lon_grid"].astype(str))

print(f"transects           : {len(t)}")
print(f"unique grid points  : {t['grid_id'].nunique()}")
print("\ntransects per grid point:")
for gid, n in t["grid_id"].value_counts().items():
    print(f"   {gid:<24} {n} transects")

print("\nThis is why only 2 points were downloaded: all 393 transects")
print("fall into these 2 cells. Downloading 393 would fetch the same")
print("2 series 393 times over.")


# ==========================================================
banner("STEP 2  Loading downloaded daily data")

daily_files = glob.glob(os.path.join(DAILY_DIR, "*", "daily_data.csv"))
if not daily_files:
    alt = os.path.join(DATA_DIR, "era5_daily_all_grid_points.csv")
    if os.path.exists(alt):
        daily_files = [alt]
    else:
        sys.exit(f"ERROR: no daily_data.csv found under {DAILY_DIR}")

print(f"daily files found : {len(daily_files)}")
frames = []
for f in daily_files:
    d = pd.read_csv(f)
    frames.append(d)
    print(f"   {os.path.relpath(f, PROJECT_DIR)}  ({len(d):,} rows)")

daily = pd.concat(frames, ignore_index=True)
daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
daily = daily.dropna(subset=["date"])

# normalise grid columns to match
daily["lat_grid"] = round_grid(daily["lat_grid"])
daily["lon_grid"] = round_grid(daily["lon_grid"])
daily["grid_id"] = ("lat" + daily["lat_grid"].astype(str)
                    + "_lon" + daily["lon_grid"].astype(str))

print(f"\ntotal daily rows  : {len(daily):,}")
print(f"date range        : {daily['date'].min().date()} -> "
      f"{daily['date'].max().date()}")
print(f"grid ids in data  : {sorted(daily['grid_id'].unique())}")


# ==========================================================
banner("STEP 3  Hs dynamic range check  (the whole point)")

print(f"{'metric':<20}{'monthly (old)':>16}{'daily (new)':>16}")
print("-" * 52)
print(f"{'Hs min':<20}{0.45:>16.2f}{daily['Hs_mean'].min():>16.2f}")
print(f"{'Hs mean-of-means':<20}{'~0.7':>16}{daily['Hs_mean'].mean():>16.2f}")
print(f"{'Hs_max max':<20}{1.04:>16.2f}{daily['Hs_max'].max():>16.2f}")
print(f"{'Hs_max p99':<20}{'--':>16}{daily['Hs_max'].quantile(0.99):>16.2f}")

storm_days = (daily["Hs_max"] > 2.0).sum()
big_storm  = (daily["Hs_max"] > 3.0).sum()
print(f"\ndays with Hs_max > 2 m : {storm_days:,} "
      f"({100*storm_days/len(daily):.1f}%)")
print(f"days with Hs_max > 3 m : {big_storm:,} "
      f"({100*big_storm/len(daily):.2f}%)")

if daily["Hs_max"].max() > 2.5:
    print("\n>>> DYNAMIC RANGE RESTORED. The storm peaks that Dean")
    print(">>> equilibrium needs are now present. Re-testing the")
    print(">>> physics on this data is worthwhile.")
else:
    print("\n>>> Hs_max still low. Check the download covered enough")
    print(">>> of the record, or that swh extracted correctly.")


# ==========================================================
banner("STEP 4  Mapping daily data to all 393 transects")

grid_daily = {gid: g.sort_values("date").reset_index(drop=True)
              for gid, g in daily.groupby("grid_id")}

missing = set(t["grid_id"]) - set(grid_daily)
if missing:
    print(f"WARNING: {len(missing)} grid id(s) needed but not downloaded:")
    for gid in missing:
        n = (t["grid_id"] == gid).sum()
        print(f"   {gid}  ({n} transects affected)")
    print("Those transects cannot be built until their point is fetched.")

rows = []
for _, tr in t.iterrows():
    gid = tr["grid_id"]
    if gid not in grid_daily:
        continue
    g = grid_daily[gid].copy()
    g["transect_id"] = tr["transect_id"]
    rows.append(g)

mapped = pd.concat(rows, ignore_index=True)

keep = ["transect_id", "date", "Hs_max", "Hs_mean", "Tp_mean",
        "Dir_mean", "wind_speed", "wind_dir", "lat_grid", "lon_grid"]
keep = [c for c in keep if c in mapped.columns]
mapped = mapped[keep]

out_path = os.path.join(OUT_DIR, "ALL_transects_era5_DAILY_combined.csv")
mapped.to_csv(out_path, index=False)

print(f"mapped rows      : {len(mapped):,}")
print(f"transects covered: {mapped['transect_id'].nunique()} / {len(t)}")
print(f"SAVED -> {out_path}")

print("\nNOTE: all transects in the same grid cell share identical wave")
print("forcing, exactly as before. The daily data fixes the TIME")
print("resolution (storms), not the SPATIAL resolution. Per-transect")
print("discrimination still comes from geometry (shore_normal,")
print("alongshore_norm), which you already have in transect_geometry.csv.")

banner("DONE  ->  next: rebuild sequences from the daily file")
print("The daily combined file is now ready to feed a v7 sequence")
print("builder. Ask for combine_and_prepare_v7.py, which will use")
print("Hs_max / Hs_std at daily resolution inside each 3-month block.")