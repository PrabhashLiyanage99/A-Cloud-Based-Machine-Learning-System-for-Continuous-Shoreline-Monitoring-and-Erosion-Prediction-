"""
download_era5_daily_kalido.py
===========================================================
Daily ERA5 for Calido (Kalido) Beach, Kalutara, Sri Lanka.

Same approach that worked for Matagorda: pull the raw hourly
reanalysis at 4 times a day and aggregate to daily max/mean in
Python. The 'daily-statistics' derived dataset hits server-side
cost limits, so it is avoided.

SITE
----
    latitude   6.55 - 6.60 N
    longitude  79.95 E
    about 40 km south of Colombo, roughly 5.5 km of shoreline
    Kalu Ganga estuary at the southern end

THREE THINGS THIS SCRIPT HANDLES THAT THE MATAGORDA ONE DID NOT
---------------------------------------------------------------
1  LAND vs OCEAN CELLS
   ERA5 wave variables exist only over water. Matagorda sits on
   a wide open coast, so the nearest cell was always ocean. The
   Sri Lankan west coast runs north-south with the ocean to the
   WEST, so a cell centred on 80.00 E is likely inland and will
   return all-NaN wave fields.

   This script downloads a small block of cells, measures how
   much valid wave data each one has, and keeps only genuine
   ocean cells, reporting what it found.

2  NOURISHMENT FLAGS
   Calido Beach was artificially nourished between 2017 and
   2020: roughly 300,000 m3 of dredged sand placed along a 2 km
   by 25 m stretch. Reported effects are large -- mean EPR rose
   from about 0.96 to about 6.00 m/yr and the shoreline change
   envelope fell from about 60 m to about 21 m.

   During that period shoreline movement was driven by dredgers,
   not by waves. Any model trained across it learns a
   wave-to-shoreline relationship that did not exist. Two
   earlier disturbances matter as well: the May 2017 sandbar
   breach and the widening of the Kalu Ganga estuary.

   Every daily row is therefore labelled:

       period = pre_nourishment   up to 2017-04-30
                disturbance       2017-05-01 .. 2017-12-31
                nourishment       2018-01-01 .. 2020-12-31
                post_nourishment  2021-01-01 onward

   Nothing is deleted here. The flag travels with the data so
   the modelling stage can choose. The recommended default is to
   train on pre_nourishment only.

3  MONSOON LABELS
   Unlike Matagorda, this coast has a strong, repeating seasonal
   forcing, which is the main reason to expect a better result
   here:

       SW monsoon  May - Sep    large waves, erosion
       NE monsoon  Dec - Feb    small waves, accretion
       inter-monsoon Mar-Apr, Oct-Nov

   A monsoon label is attached to each day so the seasonal
   signal can be quantified before any model is built.

BEFORE RUNNING
--------------
    pip install cdsapi xarray netCDF4 pandas numpy

Needs ~/.cdsapirc with the same credentials used for Matagorda.

Run:
    cd /d "D:\\Shoeline Research"
    python download_era5_daily_kalido.py

Expect several hours if the CDS queue is busy. It is
resume-safe: already-downloaded blocks are skipped.
===========================================================
"""

import os
import sys
import zipfile

import numpy as np
import pandas as pd

# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(PROJECT_DIR, "Data", "era5_daily_kalido")

SITE_NAME = "kalido"
SITE_LAT  = 6.575          # midpoint of 6.55 - 6.60 N
SITE_LON  = 79.95

# Block of ERA5 cells to test. The ocean is WEST, so the search
# extends further west than east.
LAT_CELLS = [6.50, 6.75]
LON_CELLS = [79.50, 79.75, 80.00]

START_YEAR = 1984
END_YEAR   = 2026
YEAR_CHUNK = 2
TIMES = ["00:00", "06:00", "12:00", "18:00"]

MIN_VALID_FRAC = 0.90      # a cell is 'ocean' above this

# Calido Beach intervention timeline
SANDBAR_BREACH   = "2017-05-01"
NOURISH_START    = "2018-01-01"
NOURISH_END      = "2020-12-31"

WAVE_VARS = [
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_period",
    "mean_wave_direction",
]
WIND_VARS = ["10m_u_component_of_wind", "10m_v_component_of_wind"]

os.makedirs(OUTPUT_DIR, exist_ok=True)


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
banner("SITE")

print(f"site        : Calido (Kalido) Beach, Kalutara")
print(f"centre      : {SITE_LAT} N, {SITE_LON} E")
print(f"period      : {START_YEAR} - {END_YEAR}")
print(f"cells tested: {len(LAT_CELLS)} lat x {len(LON_CELLS)} lon = "
      f"{len(LAT_CELLS)*len(LON_CELLS)}")
print()
print("Ocean lies WEST of this coast, so cells at 80.00 E may be")
print("inland and return no wave data. Validity is checked below.")

try:
    import cdsapi
    import xarray as xr
except ImportError as e:
    sys.exit(f"ERROR: missing package ({e}).\n"
             f"Run: pip install cdsapi xarray netCDF4")

year_blocks = []
y = START_YEAR
while y <= END_YEAR:
    y2 = min(y + YEAR_CHUNK - 1, END_YEAR)
    year_blocks.append((y, y2))
    y = y2 + 1
print(f"\nyear blocks : {len(year_blocks)}")

client = cdsapi.Client()


def retrieve(lat, lon, variables, y0, y1, target):
    """One CDS request for a single cell, padded by half a degree."""
    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": variables,
            "year": [str(v) for v in range(y0, y1 + 1)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": TIMES,
            "area": [lat + 0.25, lon - 0.25, lat - 0.25, lon + 0.25],
            "format": "netcdf",
        },
        target,
    )


def to_nc_files(path, extract_to):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as z:
            z.extractall(extract_to)
            names = [n for n in z.namelist() if n.endswith(".nc")]
        return [os.path.join(extract_to, n) for n in names]
    return [path]


def read_point(nc_files, lat, lon):
    frames = []
    for f in nc_files:
        try:
            ds = xr.open_dataset(f)
            pt = ds.sel(latitude=lat, longitude=lon, method="nearest")
            frames.append(pt.to_dataframe().reset_index())
            ds.close()
        except Exception as e:
            print(f"      read failed on {os.path.basename(f)}: {str(e)[:50]}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ==========================================================
banner("STEP 1  Probing which cells are ocean")

print("Downloading one short block per cell to test for wave data.\n")

probe_y0, probe_y1 = 2015, 2016
ocean_cells = []

for lat in LAT_CELLS:
    for lon in LON_CELLS:
        cid = f"lat{lat}_lon{lon}"
        cdir = os.path.join(OUTPUT_DIR, cid)
        os.makedirs(cdir, exist_ok=True)
        probe = os.path.join(cdir, f"probe_{probe_y0}_{probe_y1}.nc")

        print(f"  {cid}")
        try:
            if not os.path.exists(probe):
                retrieve(lat, lon, WAVE_VARS, probe_y0, probe_y1, probe)
            df = read_point(to_nc_files(probe, cdir), lat, lon)
            if df.empty or "swh" not in df.columns:
                print("      no wave variable returned -> LAND")
                continue
            frac = float(df["swh"].notna().mean())
            print(f"      valid swh: {100*frac:.1f}%", end="")
            if frac >= MIN_VALID_FRAC:
                hs = df["swh"].dropna()
                print(f"   -> OCEAN   Hs {hs.min():.2f} - {hs.max():.2f} m")
                ocean_cells.append(dict(
                    lat=lat, lon=lon, cell_id=cid, valid_frac=frac,
                    dist_km=float(np.hypot((lat - SITE_LAT) * 110.6,
                                           (lon - SITE_LON) * 110.6
                                           * np.cos(np.radians(SITE_LAT)))),
                ))
            else:
                print("   -> mostly land, skipped")
        except Exception as e:
            print(f"      probe failed: {str(e)[:70]}")

if not ocean_cells:
    sys.exit("\nERROR: no ocean cells found. Widen LON_CELLS westward "
             "(e.g. add 79.25) and retry.")

cells = pd.DataFrame(ocean_cells).sort_values("dist_km").reset_index(drop=True)

banner("OCEAN CELLS FOUND")
print(f"{'cell':<22}{'valid %':>9}{'dist to site km':>18}")
print("-" * 49)
for _, c in cells.iterrows():
    print(f"{c['cell_id']:<22}{100*c['valid_frac']:>9.1f}{c['dist_km']:>18.1f}")

print(f"\nnearest usable cell: {cells.iloc[0]['cell_id']} "
      f"({cells.iloc[0]['dist_km']:.1f} km from the site)")
print()
print("NOTE ON SPATIAL RESOLUTION")
print("  ERA5 cells are 0.25 deg, about 27 km. This shoreline is about")
print("  5.5 km long, so every transect will share one wave series, as")
print("  at Matagorda. Daily data fixes TIME resolution only. Any")
print("  per-transect discrimination has to come from geometry.")

KEEP = cells.head(2)
print(f"\ndownloading the full record for {len(KEEP)} cell(s)")


# ==========================================================
banner("STEP 2  Full download")

all_daily = []

for _, c in KEEP.iterrows():
    lat, lon, cid = c["lat"], c["lon"], c["cell_id"]
    cdir = os.path.join(OUTPUT_DIR, cid)
    os.makedirs(cdir, exist_ok=True)

    print(f"\n{'='*58}\nCELL {cid}\n{'='*58}")

    waves, winds = [], []
    for i, (y0, y1) in enumerate(year_blocks):
        tag = f"{y0}_{y1}"
        print(f"  block {i+1}/{len(year_blocks)}  {y0}-{y1}")

        try:
            wf = os.path.join(cdir, f"wave_{tag}.nc")
            if not os.path.exists(wf):
                retrieve(lat, lon, WAVE_VARS, y0, y1, wf)
            waves.append(read_point(to_nc_files(wf, cdir), lat, lon))

            nf = os.path.join(cdir, f"wind_{tag}.nc")
            if not os.path.exists(nf):
                retrieve(lat, lon, WIND_VARS, y0, y1, nf)
            winds.append(read_point(to_nc_files(nf, cdir), lat, lon))

            print("     ok")
        except Exception as e:
            print(f"     FAILED: {str(e)[:70]}")
            continue

    if not waves:
        print(f"  nothing retrieved for {cid}")
        continue

    wave_df = pd.concat(waves, ignore_index=True)
    wind_df = pd.concat(winds, ignore_index=True) if winds else pd.DataFrame()

    tcol = "valid_time" if "valid_time" in wave_df.columns else "time"
    wave_df["date"] = pd.to_datetime(wave_df[tcol]).dt.date

    daily = wave_df.groupby("date").agg(
        Hs_max=("swh", "max"),
        Hs_mean=("swh", "mean"),
        Hs_min=("swh", "min"),
        Tp_mean=("mwp", "mean"),
        Dir_mean=("mwd", "mean"),
        n_times=("swh", "size"),
    ).reset_index()

    if not wind_df.empty:
        tcol_w = "valid_time" if "valid_time" in wind_df.columns else "time"
        wind_df["date"] = pd.to_datetime(wind_df[tcol_w]).dt.date
        dw = wind_df.groupby("date").agg(
            u10=("u10", "mean"), v10=("v10", "mean")).reset_index()
        daily = daily.merge(dw, on="date", how="left")
        daily["wind_speed"] = np.hypot(daily["u10"], daily["v10"])
        daily["wind_dir"] = (np.degrees(
            np.arctan2(daily["u10"], daily["v10"])) + 360) % 360
    else:
        daily["wind_speed"] = np.nan
        daily["wind_dir"] = np.nan

    daily["lat_grid"] = lat
    daily["lon_grid"] = lon
    daily["cell_id"] = cid

    daily.to_csv(os.path.join(cdir, "daily_data.csv"), index=False)
    all_daily.append(daily)
    print(f"\n  {len(daily):,} daily rows saved")

if not all_daily:
    sys.exit("\nERROR: no data downloaded. Check the messages above.")


# ==========================================================
banner("STEP 3  Labelling periods and monsoons")

df = pd.concat(all_daily, ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["cell_id", "date"]).reset_index(drop=True)

breach = pd.Timestamp(SANDBAR_BREACH)
n0 = pd.Timestamp(NOURISH_START)
n1 = pd.Timestamp(NOURISH_END)

df["period"] = "pre_nourishment"
df.loc[df["date"] >= breach, "period"] = "disturbance"
df.loc[df["date"] >= n0, "period"] = "nourishment"
df.loc[df["date"] > n1, "period"] = "post_nourishment"
df["wave_driven"] = (~df["period"].isin(["disturbance", "nourishment"])).astype(int)

m = df["date"].dt.month
df["monsoon"] = "inter_monsoon"
df.loc[m.isin([5, 6, 7, 8, 9]), "monsoon"] = "SW_monsoon"
df.loc[m.isin([12, 1, 2]), "monsoon"] = "NE_monsoon"

print(f"{'period':<20}{'days':>9}{'years':>8}{'mean Hs':>10}{'max Hs':>9}")
print("-" * 56)
for p in ["pre_nourishment", "disturbance", "nourishment",
          "post_nourishment"]:
    g = df[df["period"] == p]
    if not len(g):
        continue
    print(f"{p:<20}{len(g):>9,}{len(g)/365.25:>8.1f}"
          f"{g['Hs_mean'].mean():>10.2f}{g['Hs_max'].max():>9.2f}")

usable = df[df["wave_driven"] == 1]
print(f"\nwave-driven days : {len(usable):,} "
      f"({100*len(usable)/len(df):.1f}%)")
print(f"pre-nourishment  : {(df['period']=='pre_nourishment').sum():,} days"
      f"  ({(df['period']=='pre_nourishment').sum()/365.25:.1f} years)")

print(f"\n{'monsoon':<16}{'days':>9}{'mean Hs':>10}{'max Hs':>9}"
      f"{'days > 2m':>11}")
print("-" * 55)
for s in ["SW_monsoon", "NE_monsoon", "inter_monsoon"]:
    g = df[df["monsoon"] == s]
    if not len(g):
        continue
    print(f"{s:<16}{len(g):>9,}{g['Hs_mean'].mean():>10.2f}"
          f"{g['Hs_max'].max():>9.2f}{(g['Hs_max']>2).sum():>11,}")

sw = df[df["monsoon"] == "SW_monsoon"]["Hs_mean"].mean()
ne = df[df["monsoon"] == "NE_monsoon"]["Hs_mean"].mean()
if np.isfinite(sw) and np.isfinite(ne) and ne > 0:
    print(f"\nSW / NE mean Hs ratio : {sw/ne:.2f}")
    print("Matagorda had no comparable seasonal contrast. A ratio well")
    print("above 1 means a repeating, wave-driven seasonal cycle, which")
    print("is the main reason to expect a better result here.")


# ==========================================================
banner("SAVING")

out = os.path.join(PROJECT_DIR, "Data",
                   f"era5_daily_{SITE_NAME}_all.csv")
cols = ["date", "cell_id", "lat_grid", "lon_grid",
        "Hs_max", "Hs_mean", "Hs_min", "Tp_mean", "Dir_mean",
        "wind_speed", "wind_dir", "n_times",
        "period", "wave_driven", "monsoon"]
df[[c for c in cols if c in df.columns]].to_csv(out, index=False)

cells_out = os.path.join(PROJECT_DIR, "Data",
                         f"era5_cells_{SITE_NAME}.csv")
cells.to_csv(cells_out, index=False)

print(f"  {out}")
print(f"  {cells_out}")
print(f"\ntotal rows   : {len(df):,}")
print(f"date range   : {df['date'].min().date()} -> {df['date'].max().date()}")
print(f"Hs_max range : {df['Hs_max'].min():.2f} .. {df['Hs_max'].max():.2f} m")


banner("NEXT")
print("1  Get the CoastSat transects and chainage from the partner team.")
print("   Ask for transect BEARINGS too -- deriving them from coordinates")
print("   was extra work at Matagorda.")
print()
print("2  Run a feasibility check BEFORE building any model:")
print("     - measurement noise vs seasonal signal (SNR)")
print("     - ridge probe R2 at 3-month aggregation")
print("     - how many years survive after dropping 2017-2020")
print("   At Matagorda the persistence MAE was 8.11 m against a 5.02 m")
print("   noise floor, leaving only about 3 m to predict and a skill of")
print("   +0.018 +/- 0.088. Check the equivalent numbers here first.")
print()
print("3  Train on period == 'pre_nourishment' by default.")
print("   Across 2017-2020 the shoreline was moved by dredgers, so a")
print("   wave-driven model cannot learn anything valid from it.")