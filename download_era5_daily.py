"""
download_era5_daily_v3.py
===========================================================
'derived-era5-single-levels-daily-statistics' dataset eke
"cost limits exceeded" eka - server-side globally process karana
adaptor ekaka known limitation ekak (area kudu unath vaadi na).

Fix: 'reanalysis-era5-single-levels' (raw hourly) dataset ekama
(monthly averages download karaddi use kala eka) use karala,
day ekakata times 4ak (00,06,12,18 UTC) select karala, Python
ekenma daily max/mean calculate karanawa.

Run:
    python download_era5_daily_v3.py
===========================================================
"""

import cdsapi
import pandas as pd
import numpy as np
import os
import zipfile
import xarray as xr

ERA5_COMBINED_FILE = "./data/ALL_transects_era5_combined_FINAL.csv"
OUTPUT_DIR = "./data/era5_daily"
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_YEAR = 1984
END_YEAR = 2025
YEAR_CHUNK = 2   # raw hourly data nisa, tikak podi chunks (1-2 years) hodai

TIMES = ["00:00", "06:00", "12:00", "18:00"]   # 24 hrs walata wenas - 4ak witharai

# ------------------------------------------------------------
# STEP 1: Unique ERA5 grid points
# ------------------------------------------------------------
df = pd.read_csv(ERA5_COMBINED_FILE)
unique_points = df.groupby(["shoreline_cross_lat", "shoreline_cross_lon"]).size().reset_index()

def round_to_era5_grid(val, res=0.25):
    return round(val / res) * res

unique_points["lat_grid"] = unique_points["shoreline_cross_lat"].apply(round_to_era5_grid)
unique_points["lon_grid"] = unique_points["shoreline_cross_lon"].apply(round_to_era5_grid)
unique_grid_points = unique_points[["lat_grid", "lon_grid"]].drop_duplicates().reset_index(drop=True)

print(f"Total unique ERA5 grid points needed: {len(unique_grid_points)}")
print(unique_grid_points)

year_blocks = []
y = START_YEAR
while y <= END_YEAR:
    y_end = min(y + YEAR_CHUNK - 1, END_YEAR)
    year_blocks.append((y, y_end))
    y = y_end + 1
print(f"\nYear blocks ({len(year_blocks)} total)")

c = cdsapi.Client()


def download_hourly(lat, lon, variable_list, year_start, year_end, output_zip):
    area = [lat + 0.5, lon - 0.5, lat - 0.5, lon + 0.5]
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": variable_list,
            "year": [str(y) for y in range(year_start, year_end + 1)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": TIMES,
            "area": area,
            "format": "netcdf",
        },
        output_zip,
    )


def extract_nc_from_zip_or_direct(path, extract_to):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as z:
            z.extractall(extract_to)
            nc_files = [f for f in z.namelist() if f.endswith(".nc")]
        return [os.path.join(extract_to, f) for f in nc_files]
    else:
        # sometimes CDS returns a plain .nc file even if we named it .zip
        return [path]


def load_point_series(nc_files, lat, lon):
    dfs = []
    for f in nc_files:
        ds = xr.open_dataset(f)
        point = ds.sel(latitude=lat, longitude=lon, method="nearest")
        dfs.append(point.to_dataframe().reset_index())
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


WAVE_VARS = [
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_period",
    "mean_wave_direction",
]
WIND_VARS = ["10m_u_component_of_wind", "10m_v_component_of_wind"]

all_results = []

for idx, row in unique_grid_points.iterrows():
    lat, lon = row["lat_grid"], row["lon_grid"]
    point_id = f"lat{lat}_lon{lon}"
    point_dir = os.path.join(OUTPUT_DIR, point_id)
    os.makedirs(point_dir, exist_ok=True)

    print(f"\n{'='*60}\n[{idx+1}/{len(unique_grid_points)}] Grid point: {point_id}\n{'='*60}")

    point_wave = []
    point_wind = []

    for block_idx, (y_start, y_end) in enumerate(year_blocks):
        block_tag = f"{y_start}_{y_end}"
        print(f"\n  Block {block_idx+1}/{len(year_blocks)}: {y_start}-{y_end}")

        try:
            wave_zip = os.path.join(point_dir, f"wave_hourly_{block_tag}.nc")
            if not os.path.exists(wave_zip):
                download_hourly(lat, lon, WAVE_VARS, y_start, y_end, wave_zip)
            nc = extract_nc_from_zip_or_direct(wave_zip, point_dir)
            point_wave.append(load_point_series(nc, lat, lon))

            wind_zip = os.path.join(point_dir, f"wind_hourly_{block_tag}.nc")
            if not os.path.exists(wind_zip):
                download_hourly(lat, lon, WIND_VARS, y_start, y_end, wind_zip)
            nc = extract_nc_from_zip_or_direct(wind_zip, point_dir)
            point_wind.append(load_point_series(nc, lat, lon))

            print(f"    OK: {y_start}-{y_end} downloaded")

        except Exception as e:
            print(f"    ERROR for block {y_start}-{y_end}: {e}")
            continue

    if not point_wave:
        print(f"  No data collected for {point_id}, skipping.")
        continue

    wave_df = pd.concat(point_wave, ignore_index=True)
    wind_df = pd.concat(point_wind, ignore_index=True)

    # ------------------------------------------------------------
    # STEP: 4x-daily values -> DAILY max/mean aggregate karanawa
    # ------------------------------------------------------------
    time_col = "valid_time" if "valid_time" in wave_df.columns else "time"
    wave_df["date"] = pd.to_datetime(wave_df[time_col]).dt.date
    wind_df["date"] = pd.to_datetime(wind_df[time_col]).dt.date

    daily_wave = wave_df.groupby("date").agg(
        Hs_max=("swh", "max"),
        Hs_mean=("swh", "mean"),
        Tp_mean=("mwp", "mean"),
        Dir_mean=("mwd", "mean"),
    ).reset_index()

    daily_wind = wind_df.groupby("date").agg(
        u10_mean=("u10", "mean"),
        v10_mean=("v10", "mean"),
    ).reset_index()

    merged = daily_wave.merge(daily_wind, on="date", how="left")
    merged["wind_speed"] = np.sqrt(merged["u10_mean"] ** 2 + merged["v10_mean"] ** 2)
    merged["wind_dir"] = (np.degrees(np.arctan2(merged["u10_mean"], merged["v10_mean"])) + 360) % 360
    merged["lat_grid"] = lat
    merged["lon_grid"] = lon

    out_csv = os.path.join(point_dir, "daily_data.csv")
    merged.to_csv(out_csv, index=False)
    all_results.append(merged)

    print(f"\n  Saved {len(merged)} daily rows for {point_id}.")
    print(f"  Hs_max range: {merged['Hs_max'].min():.2f} - {merged['Hs_max'].max():.2f} m")

if all_results:
    combined_daily = pd.concat(all_results, ignore_index=True)
    combined_daily.to_csv("./data/era5_daily_all_grid_points.csv", index=False)
    print(f"\n\nDONE. Combined daily file: ./data/era5_daily_all_grid_points.csv")
    print(f"Total rows: {len(combined_daily)}")
    print(f"Overall Hs_max range: {combined_daily['Hs_max'].min():.2f} - {combined_daily['Hs_max'].max():.2f} m")
    print("(compare this to your monthly-mean range of 0.45-1.04m)")
else:
    print("\n\nNo data downloaded successfully - check errors above.")