"""
Download ERA5 total runoff for Kalu Ganga catchment area.
Then aggregate to 3-month blocks matching the Kalido pipeline.

Kalu Ganga basin:
  - Source: Sri Pada Peak (~6.8°N, 80.5°E, elevation 2400m)
  - Mouth:  Kalutara      (~6.58°N, 79.96°E)
  - Basin area: 2,766 km²
  - ERA5 bounding box covers the full catchment

Usage:
  cd "D:\Shoeline Research"
  .venv\Scripts\activate
  py -3.12 download_era5_runoff_kalido.py
"""

import os
import cdsapi
import numpy as np
import pandas as pd
import xarray as xr

# ── paths ────────────────────────────────────────────────────
OUT_DIR  = os.path.join("Data", "era5_runoff_kalido")
NC_FILE  = os.path.join(OUT_DIR, "era5_runoff_kaluganga_raw.nc")
CSV_FILE = os.path.join(OUT_DIR, "era5_runoff_kaluganga_daily.csv")
BLOCK_FILE = os.path.join(OUT_DIR, "era5_runoff_kaluganga_3mo_blocks.csv")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Kalu Ganga catchment bounding box ────────────────────────
# Generous box covering full basin from Adam's Peak to Kalutara
NORTH = 7.00   # above Sri Pada source
SOUTH = 6.25   # below Kalutara mouth
WEST  = 79.75  # coast side
EAST  = 80.85  # eastern extent of upper catchment

# ERA5 grid is 0.25° → this gives ~4×5 = 20 grid cells
# covering the full 2,766 km² basin

START_YEAR = int(os.getenv("ERA5_RUNOFF_START_YEAR", "2010"))
END_YEAR = int(os.getenv("ERA5_RUNOFF_END_YEAR", "2026"))
YEAR_CHUNK_SIZE = int(os.getenv("ERA5_RUNOFF_YEAR_CHUNK", "1"))
YEARS = [str(y) for y in range(START_YEAR, END_YEAR + 1)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]
DAYS = [f"{d:02d}" for d in range(1, 32)]

# ── STEP 1: Download ────────────────────────────────────────
def download():
    if os.path.exists(NC_FILE):
        print(f"[SKIP] {NC_FILE} already exists ({os.path.getsize(NC_FILE)/1e6:.1f} MB)")
        return

    print("=" * 60)
    print("DOWNLOADING ERA5 runoff for Kalu Ganga basin")
    print(f"  Area: N={NORTH} S={SOUTH} W={WEST} E={EAST}")
    print(f"  Years: {START_YEAR}–{END_YEAR} (chunk size: {YEAR_CHUNK_SIZE})")
    print("  This may take 10–30 minutes per chunk...")
    print("=" * 60)

    c = cdsapi.Client()
    year_blocks = []
    start = START_YEAR
    while start <= END_YEAR:
        end = min(start + YEAR_CHUNK_SIZE - 1, END_YEAR)
        year_blocks.append((start, end))
        start = end + 1

    downloaded_chunks = []
    last_error = None
    for start_year, end_year in year_blocks:
        block_years = [str(y) for y in range(start_year, end_year + 1)]
        chunk_file = NC_FILE.replace('.nc', f'_{start_year}_{end_year}.nc')
        if os.path.exists(chunk_file):
            downloaded_chunks.append(chunk_file)
            print(f"[SKIP] {chunk_file} already exists")
            continue

        print(f"\n[CHUNK {start_year}-{end_year}] Requesting {len(block_years)} year(s)...")
        for variable_name in ['surface_runoff', 'runoff', 'sub_surface_runoff']:
            try:
                c.retrieve(
                    'reanalysis-era5-land',
                    {
                        'variable': variable_name,
                        'year': block_years,
                        'month': MONTHS,
                        'day': DAYS,
                        'time': '12:00',
                        'area': [NORTH, WEST, SOUTH, EAST],
                        'format': 'netcdf',
                    },
                    chunk_file
                )
                downloaded_chunks.append(chunk_file)
                print(f"[OK] Downloaded → {chunk_file} ({os.path.getsize(chunk_file)/1e6:.1f} MB)")
                break
            except Exception as exc:
                last_error = exc
                print(f"  [WARN] variable '{variable_name}' failed: {exc}")
        else:
            raise RuntimeError(f"All runoff download attempts failed for {start_year}-{end_year}. Last error: {last_error}")

    if not downloaded_chunks:
        raise RuntimeError("No runoff chunks were downloaded.")

    if len(downloaded_chunks) == 1:
        os.replace(downloaded_chunks[0], NC_FILE)
    else:
        combined = xr.open_mfdataset(downloaded_chunks, combine='by_coords', engine='netcdf4')
        combined.to_netcdf(NC_FILE)
        for chunk_file in downloaded_chunks:
            if chunk_file != NC_FILE and os.path.exists(chunk_file):
                os.remove(chunk_file)

    print(f"[OK] Combined download → {NC_FILE} ({os.path.getsize(NC_FILE)/1e6:.1f} MB)")


# ── STEP 2: NetCDF → daily CSV ──────────────────────────────
def nc_to_daily_csv():
    if os.path.exists(CSV_FILE):
        print(f"[SKIP] {CSV_FILE} already exists")
        return

    print("\n" + "=" * 60)
    print("CONVERTING NetCDF → daily CSV")
    print("=" * 60)

    ds = xr.open_dataset(NC_FILE)
    print(f"  Variables: {list(ds.data_vars)}")
    print(f"  Dims: {dict(ds.dims)}")

    # ERA5-Land runoff variables are commonly named 'surface_runoff'
    # or 'sub_surface_runoff'; fall back to the first available variable.
    var_name = None
    for candidate in ['surface_runoff', 'sub_surface_runoff', 'runoff', 'ro', 'total_runoff']:
        if candidate in ds.data_vars:
            var_name = candidate
            break
    if var_name is None:
        # use first variable
        var_name = next(iter(ds.data_vars))
        print(f"  [WARN] Using variable '{var_name}' (expected 'ro')")

    da = ds[var_name]
    print(f"  Shape: {da.shape}")
    print(f"  Units: {da.attrs.get('units', 'unknown')}")

    # Spatial mean across all grid cells in the catchment box
    # This gives basin-average runoff per day
    daily = da.mean(dim=['latitude', 'longitude']).to_dataframe(name='runoff_m')

    # Reset index to get date column
    daily = daily.reset_index()
    if 'time' in daily.columns:
        daily = daily.rename(columns={'time': 'date'})
    elif 'valid_time' in daily.columns:
        daily = daily.rename(columns={'valid_time': 'date'})

    daily['date'] = pd.to_datetime(daily['date'])
    daily = daily[['date', 'runoff_m']].sort_values('date').reset_index(drop=True)

    # Convert m/day to mm/day for readability
    daily['runoff_mm'] = daily['runoff_m'] * 1000.0

    # Convert to approximate discharge (m³/s) using basin area
    # Q = runoff_m × basin_area / seconds_per_day
    BASIN_AREA_M2 = 2766e6  # 2,766 km² in m²
    SECONDS_PER_DAY = 86400
    daily['discharge_m3s'] = daily['runoff_m'] * BASIN_AREA_M2 / SECONDS_PER_DAY

    daily.to_csv(CSV_FILE, index=False)
    print(f"\n  Rows: {len(daily)}")
    print(f"  Date range: {daily['date'].min()} → {daily['date'].max()}")
    print(f"  Runoff (mm/day): {daily['runoff_mm'].min():.2f} – {daily['runoff_mm'].max():.2f}")
    print(f"  Discharge (m³/s): {daily['discharge_m3s'].min():.1f} – {daily['discharge_m3s'].max():.1f}")
    print(f"  [OK] → {CSV_FILE}")


# ── STEP 3: Aggregate to 3-month blocks ─────────────────────
def aggregate_to_blocks():
    """
    Same integer block arithmetic as combine_and_prepare_kalido.py:
      block_idx = (year*12 + month-1) // 3
    """
    print("\n" + "=" * 60)
    print("AGGREGATING to 3-month blocks")
    print("=" * 60)

    daily = pd.read_csv(CSV_FILE, parse_dates=['date'])

    # Integer block index (same formula as pipeline)
    SEASON_MONTHS = 3
    daily['year'] = daily['date'].dt.year
    daily['month'] = daily['date'].dt.month
    daily['block_idx'] = (daily['year'] * 12 + daily['month'] - 1) // SEASON_MONTHS

    # Per-block features
    blocks = daily.groupby('block_idx').agg(
        # Timing
        block_start=('date', 'min'),
        block_end=('date', 'max'),
        n_days=('date', 'count'),

        # Runoff features (mm/day)
        runoff_mean=('runoff_mm', 'mean'),
        runoff_max=('runoff_mm', 'max'),
        runoff_std=('runoff_mm', 'std'),
        runoff_sum=('runoff_mm', 'sum'),

        # Discharge features (m³/s)
        Q_mean=('discharge_m3s', 'mean'),
        Q_max=('discharge_m3s', 'max'),
        Q_std=('discharge_m3s', 'std'),
    ).reset_index()

    # Flood days: discharge above 95th percentile
    q95 = daily['discharge_m3s'].quantile(0.95)
    flood_days = daily[daily['discharge_m3s'] > q95].groupby('block_idx').size()
    blocks['flood_days'] = blocks['block_idx'].map(flood_days).fillna(0).astype(int)

    # High-flow ratio: Q_max / Q_mean (flashiness indicator)
    blocks['Q_flashiness'] = blocks['Q_max'] / blocks['Q_mean'].replace(0, np.nan)

    blocks.to_csv(BLOCK_FILE, index=False)

    print(f"  Total blocks: {len(blocks)}")
    print(f"  Date range: {blocks['block_start'].iloc[0]} → {blocks['block_end'].iloc[-1]}")
    print(f"  Q_mean range: {blocks['Q_mean'].min():.1f} – {blocks['Q_mean'].max():.1f} m³/s")
    print(f"  Q_max range:  {blocks['Q_max'].min():.1f} – {blocks['Q_max'].max():.1f} m³/s")
    print(f"  Flood days/block: {blocks['flood_days'].min()} – {blocks['flood_days'].max()}")
    print(f"  Q95 threshold: {q95:.1f} m³/s")
    print(f"  [OK] → {BLOCK_FILE}")

    # ── Sanity: monsoon signal check ─────────────────────────
    print("\n  Monsoon signal check:")
    def month_group(month_num: int) -> str:
        if 5 <= month_num <= 9:
            return 'SW_monsoon'
        if month_num in [10, 11, 12, 1]:
            return 'NE_monsoon'
        return 'inter'

    daily['month_grp'] = daily['month'].map(month_group)
    monsoon_q = daily.groupby('month_grp')['discharge_m3s'].mean()
    for season, q in monsoon_q.items():
        print(f"    {season:12s}: {q:7.1f} m³/s")

    if 'SW_monsoon' in monsoon_q.index and 'NE_monsoon' in monsoon_q.index:
        ratio = monsoon_q['SW_monsoon'] / monsoon_q['NE_monsoon']
        print(f"    SW/NE ratio: {ratio:.2f}")
        if ratio > 1.5:
            print("    ✅ Strong monsoon signal in runoff — good for model")
        else:
            print("    ⚠️  Weak monsoon contrast in runoff")


# ── STEP 4: Preview how to merge into pipeline ──────────────
def show_merge_instructions():
    print("\n" + "=" * 60)
    print("HOW TO MERGE INTO combine_and_prepare_kalido.py")
    print("=" * 60)
    print("""
In combine_and_prepare_kalido.py, after ERA5 wave features are
computed per block, merge runoff features:

    # ── Load runoff block features ──
    runoff = pd.read_csv('Data/era5_runoff_kalido/era5_runoff_kaluganga_3mo_blocks.csv')
    runoff_cols = ['block_idx', 'runoff_mean', 'runoff_max',
                   'Q_mean', 'Q_max', 'flood_days', 'Q_flashiness']
    runoff = runoff[runoff_cols]

    # ── Merge on block_idx ──
    merged = wave_blocks.merge(runoff, on='block_idx', how='left')

    # Runoff is site-level (same for all transects in a block),
    # just like ERA5 wave data with 2 grid cells.

Features added: 6 new columns
  runoff_mean   — average basin runoff (mm/day)
  runoff_max    — peak runoff in block
  Q_mean        — mean discharge (m³/s)
  Q_max         — peak discharge (m³/s)
  flood_days    — days above Q95
  Q_flashiness  — Q_max / Q_mean ratio

Total features: 27 + 6 = 33
""")


# ── MAIN ─────────────────────────────────────────────────────
if __name__ == '__main__':
    download()
    nc_to_daily_csv()
    aggregate_to_blocks()
    show_merge_instructions()
    print("\n✅ DONE. Next: merge runoff features into pipeline.")