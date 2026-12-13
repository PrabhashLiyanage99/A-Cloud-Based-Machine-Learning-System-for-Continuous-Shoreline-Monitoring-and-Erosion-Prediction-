"""
Tidal correction + beach slope + corrected chainage for Kalido Beach.

SENTINEL-1 AWARE — automatically detects ascending vs descending
orbit by trying both pass times and picking the one that reduces
shoreline noise most.

DATA SOURCES (free, no registration):
  1. TIDES:  UHSLC ERDDAP — Colombo station 115 (hourly)
             Fallback: harmonic prediction from M2/S2/K1/O1
  2. SLOPE:  Empirical from CoastSat positions + tide levels

SENTINEL-1 PASS TIMES OVER SRI LANKA (~6.5N):
  Descending: ~00:30 UTC (06:00 local, dawn)
  Ascending:  ~12:30 UTC (18:00 local, dusk)
  (Sentinel-2 would be ~05:00 UTC / 10:30 local — NOT used here)

OUTPUT FILES:
  Data/tide_kalido/
    uhslc_colombo_hourly.csv
    tide_at_satellite_dates.csv
    beach_slopes_kalido.csv
    chainage_tide_corrected.csv
    tide_3mo_blocks.csv
    tide_kalido_summary.json
    orbit_detection_report.txt

Usage:
  cd "D:\Shoeline Research"
  .venv\Scripts\activate
  pip install requests --break-system-packages
  py -3.12 download_tide_and_slope_kalido.py
"""

import os, sys, json
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from io import StringIO


def _normalize_tide_times(df):
    """Return a copy with tide times normalized to naive UTC values."""
    if df is None or 'time' not in df.columns:
        return df
    out = df.copy()
    out['time'] = pd.to_datetime(out['time'], utc=True).dt.tz_convert(None)
    return out

# ── paths ────────────────────────────────────────────────────
BASE       = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(BASE, "Data", "tide_kalido")
KALIDO_DIR = os.path.join(BASE, "Data", "kalido")

POSSIBLE_CHAINAGE_FILES = [
    os.path.join(KALIDO_DIR, "shoreline_distance_from_transcent_line_start_point_.csv"),
    os.path.join(KALIDO_DIR, "shoreline_distance_from transcent line start point.csv"),
]
CHAINAGE_FILE = next((path for path in POSSIBLE_CHAINAGE_FILES if os.path.exists(path)), None)
TRANSECT_FILE = os.path.join(KALIDO_DIR, "transect_coordinates.csv")

os.makedirs(OUT_DIR, exist_ok=True)


def safe_write_csv(df, path):
    """Write a CSV only if the target file is not already locked or present."""
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        print(f"[SKIP] {path} already exists")
        return
    df.to_csv(path, index=False)


# ── Sentinel-1 pass times (hours UTC) ───────────────────────
S1_PASS_TIMES = {
    'descending': 0.5,   # ~00:30 UTC = 06:00 local (dawn)
    'ascending':  12.5,   # ~12:30 UTC = 18:00 local (dusk)
}

# ── UHSLC Colombo ────────────────────────────────────────────
UHSLC_ID = 115


# =============================================================
# STAGE 1: Download hourly tide data from UHSLC
# =============================================================
def download_uhslc_tide():
    csv_path = os.path.join(OUT_DIR, "uhslc_colombo_hourly.csv")
    if os.path.exists(csv_path):
        sz = os.path.getsize(csv_path) / 1e6
        print(f"[SKIP] {csv_path} already exists ({sz:.1f} MB)")
        return _normalize_tide_times(pd.read_csv(csv_path, parse_dates=['time']))

    print("=" * 60)
    print("STAGE 1: Download UHSLC Colombo hourly tide")
    print("=" * 60)

    url = (
        f"https://uhslc.soest.hawaii.edu/erddap/tabledap/"
        f"global_hourly_fast.csv"
        f"?time,sea_level"
        f"&uhslc_id={UHSLC_ID}"
        f"&time>=2016-01-01T00:00:00Z"
        f"&time<=2026-12-31T23:59:59Z"
    )
    print(f"  URL: {url[:80]}...")
    print("  Downloading (1-2 min)...")

    try:
        resp = requests.get(url, timeout=180)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"\n  [ERROR] UHSLC download failed: {e}")
        print("  Will use harmonic fallback.")
        return None

    lines = resp.text.strip().split('\n')
    print(f"  Received {len(lines)} lines")

    # ERDDAP: row 1 = names, row 2 = units, row 3+ = data
    header = lines[0]
    data_lines = [header] + lines[2:]
    df = pd.read_csv(StringIO('\n'.join(data_lines)))
    df.columns = ['time', 'sea_level_mm']
    df['time'] = pd.to_datetime(df['time'])

    # Remove missing (-32767 flag)
    df = df[df['sea_level_mm'] > -10000].copy()

    # mm -> m, remove mean -> tide relative to MSL
    df['sea_level_m'] = df['sea_level_mm'] / 1000.0
    mean_sl = df['sea_level_m'].mean()
    df['tide_m'] = df['sea_level_m'] - mean_sl

    df = _normalize_tide_times(df)
    safe_write_csv(df, csv_path)

    tidal_range = df['tide_m'].quantile(0.975) - df['tide_m'].quantile(0.025)
    print(f"\n  Valid records : {len(df)}")
    print(f"  Date range   : {df['time'].min()} -> {df['time'].max()}")
    print(f"  Mean sea level: {mean_sl:.4f} m")
    print(f"  Tide range    : {df['tide_m'].min():.3f} -> {df['tide_m'].max():.3f} m")
    print(f"  95% range     : {tidal_range:.3f} m")
    print(f"  [OK] -> {csv_path}")
    return df


# =============================================================
# Harmonic fallback (if UHSLC fails)
# =============================================================
def predict_tides_harmonic(datetimes):
    """
    Simple harmonic prediction for Sri Lanka west coast.
    Constituents from literature (Colombo tide gauge analysis).
    """
    constituents = {
        'M2': {'amp': 0.15, 'phase': 120, 'speed': 28.9841},
        'S2': {'amp': 0.08, 'phase': 145, 'speed': 30.0000},
        'K1': {'amp': 0.12, 'phase': 200, 'speed': 15.0411},
        'O1': {'amp': 0.06, 'phase': 180, 'speed': 13.9430},
    }
    t0 = datetime(2000, 1, 1)
    tides = []
    for dt in datetimes:
        if pd.isna(dt):
            tides.append(np.nan)
            continue
        hours = (dt - t0).total_seconds() / 3600.0
        h = sum(c['amp'] * np.cos(np.radians(c['speed'] * hours + c['phase']))
                for c in constituents.values())
        tides.append(h)
    return np.array(tides)


# =============================================================
# STAGE 2: Get tide at satellite dates — BOTH pass times
# =============================================================
def tide_at_satellite_dates(tide_df):
    """
    Compute tide level at each CoastSat date for BOTH
    ascending and descending Sentinel-1 pass times.
    Returns dict: {'ascending': df, 'descending': df}
    """
    print("\n" + "=" * 60)
    print("STAGE 2: Tide at satellite dates (both S1 pass times)")
    print("=" * 60)

    tide_df = _normalize_tide_times(tide_df)

    chainage = pd.read_csv(CHAINAGE_FILE)
    date_cols = chainage.columns[1:]
    sat_dates = pd.to_datetime(date_cols)
    print(f"  Satellite dates: {len(sat_dates)}")

    results = {}

    for orbit, hour_utc in S1_PASS_TIMES.items():
        print(f"\n  --- {orbit.upper()} pass (~{hour_utc:.1f} UTC) ---")

        hour_int = int(hour_utc)
        minute_int = int((hour_utc - hour_int) * 60)

        rows = []
        for dt in sat_dates:
            target = pd.Timestamp(dt.year, dt.month, dt.day,
                                  hour_int, minute_int)
            tide_val = np.nan
            source = 'missing'

            if tide_df is not None:
                # Nearest hourly record
                idx = tide_df['time'].sub(target).abs().idxmin()
                nearest_row = tide_df.loc[idx]
                diff_sec = abs((nearest_row['time'] - target).total_seconds())
                if diff_sec < 7200:   # within 2 hours
                    tide_val = nearest_row['tide_m']
                    source = 'UHSLC'

            if np.isnan(tide_val):
                # Harmonic fallback
                tide_val = predict_tides_harmonic(
                    [datetime(dt.year, dt.month, dt.day,
                              hour_int, minute_int)]
                )[0]
                source = 'harmonic'

            rows.append({
                'date': dt.strftime('%Y-%m-%d'),
                'tide_m': tide_val,
                'source': source,
                'orbit': orbit,
            })

        df_orbit = pd.DataFrame(rows)
        results[orbit] = df_orbit
        valid = df_orbit['tide_m'].notna().sum()
        print(f"    Matched: {valid}/{len(sat_dates)}")
        print(f"    Tide range: {df_orbit['tide_m'].min():.3f}"
              f" -> {df_orbit['tide_m'].max():.3f} m")
        print(f"    Tide std:   {df_orbit['tide_m'].std():.4f} m")

    return results


# =============================================================
# STAGE 3: Auto-detect orbit direction
# =============================================================
def detect_orbit_direction(tide_results):
    """
    Try tidal correction with BOTH pass times.
    The correct one reduces step_sd more.

    Logic:
      - Wrong pass time -> tide at wrong hour -> correction adds noise
      - Right pass time -> tide at actual hour -> correction removes noise
      - Pick the one with LOWER corrected step_sd
    """
    print("\n" + "=" * 60)
    print("STAGE 3: Auto-detect Sentinel-1 orbit direction")
    print("=" * 60)

    chainage = pd.read_csv(CHAINAGE_FILE)
    transect_col = chainage.columns[0]
    date_cols = chainage.columns[1:]

    # Original noise
    vals = chainage[date_cols].astype(float).values
    diffs = np.diff(vals, axis=1)
    original_step_sd = np.nanstd(diffs)
    print(f"\n  Original step sd (no correction): {original_step_sd:.3f} m")

    # Default slope for quick test
    DEFAULT_SLOPE = 0.05

    report_lines = []
    noise_by_orbit = {}

    for orbit, tide_df in tide_results.items():
        tide_dict = dict(zip(tide_df['date'], tide_df['tide_m']))

        corrected = chainage.copy()
        for dc in date_cols:
            date_str = str(dc)[:10]
            tide = tide_dict.get(date_str, np.nan)
            if not np.isnan(tide):
                corrected[dc] = corrected[dc].astype(float) - tide / DEFAULT_SLOPE

        vals_c = corrected[date_cols].astype(float).values
        diffs_c = np.diff(vals_c, axis=1)
        corrected_step_sd = np.nanstd(diffs_c)
        reduction = original_step_sd - corrected_step_sd
        pct = (reduction / original_step_sd) * 100

        noise_by_orbit[orbit] = corrected_step_sd
        line = (f"  {orbit:12s}: step sd = {corrected_step_sd:.3f} m "
                f"(change = {reduction:+.3f} m, {pct:+.1f}%)")
        report_lines.append(line)
        print(line)

    # Pick winner
    best_orbit = min(noise_by_orbit, key=noise_by_orbit.get)
    best_sd = noise_by_orbit[best_orbit]
    best_reduction = original_step_sd - best_sd
    best_pct = (best_reduction / original_step_sd) * 100

    print(f"\n  >>> DETECTED: {best_orbit.upper()} pass")
    print(f"      Lowest corrected noise: {best_sd:.3f} m")

    # Confidence check
    diff_between = abs(noise_by_orbit['ascending'] - noise_by_orbit['descending'])
    if diff_between < 0.05:
        print(f"\n  WARNING: difference small ({diff_between:.3f} m)")
        print(f"  Confirm with partner if possible.")
        confidence = 'LOW'
    elif best_sd > original_step_sd:
        print(f"\n  WARNING: both corrections INCREASE noise!")
        print(f"  Tidal range may be too small relative to other noise.")
        confidence = 'UNCERTAIN'
    else:
        print(f"  Noise reduced by {best_pct:.1f}%")
        confidence = 'HIGH'

    # Save report
    report_path = os.path.join(OUT_DIR, "orbit_detection_report.txt")
    with open(report_path, 'w') as f:
        f.write("SENTINEL-1 ORBIT DIRECTION AUTO-DETECTION\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Original step sd: {original_step_sd:.3f} m\n\n")
        for line in report_lines:
            f.write(line + "\n")
        f.write(f"\nDetected orbit : {best_orbit}\n")
        f.write(f"Confidence     : {confidence}\n")
        f.write(f"\nIf partner confirms different orbit,\n")
        f.write(f"delete Data/tide_kalido/ and re-run.\n")
    print(f"  [OK] -> {report_path}")

    return best_orbit, confidence


# =============================================================
# STAGE 4: Estimate beach slope (using detected orbit)
# =============================================================
def estimate_beach_slope(tide_sat_df):
    """
    Per-transect slope: slope = tidal_range / horizontal_shift
    between high-tide and low-tide satellite images.
    """
    print("\n" + "=" * 60)
    print("STAGE 4: Beach slope estimation")
    print("=" * 60)

    chainage = pd.read_csv(CHAINAGE_FILE)
    transect_col = chainage.columns[0]
    date_cols = chainage.columns[1:]

    tide_dict = dict(zip(tide_sat_df['date'], tide_sat_df['tide_m']))
    tides = np.array([tide_dict.get(str(d)[:10], np.nan) for d in date_cols])
    valid = ~np.isnan(tides)

    if valid.sum() < 10:
        print("  [WARN] < 10 dates with tide. Using default slope 0.05")
        slopes = pd.DataFrame({
            'transect': chainage[transect_col],
            'slope': 0.05,
            'slope_source': 'default',
        })
        slopes.to_csv(os.path.join(OUT_DIR, "beach_slopes_kalido.csv"),
                       index=False)
        return slopes

    t_high = np.nanpercentile(tides, 75)
    t_low  = np.nanpercentile(tides, 25)
    tidal_range = t_high - t_low

    high_dates = date_cols[tides >= t_high]
    low_dates  = date_cols[tides <= t_low]

    print(f"  High tide dates (>= {t_high:.3f} m): {len(high_dates)}")
    print(f"  Low tide dates  (<= {t_low:.3f} m):  {len(low_dates)}")
    print(f"  IQR tidal range: {tidal_range:.3f} m")

    if tidal_range < 0.03:
        print("  [WARN] Tidal range < 0.03 m, too small for slope estimation")
        print("  Using default slope 0.05 (typical Sri Lanka west coast)")
        slopes = pd.DataFrame({
            'transect': chainage[transect_col],
            'slope': 0.05,
            'slope_source': 'default_small_range',
        })
        slopes.to_csv(os.path.join(OUT_DIR, "beach_slopes_kalido.csv"),
                       index=False)
        return slopes

    rows = []
    for _, row in chainage.iterrows():
        tid = row[transect_col]
        hv = row[high_dates].astype(float).dropna()
        lv = row[low_dates].astype(float).dropna()

        if len(hv) < 3 or len(lv) < 3:
            rows.append({'transect': tid, 'slope': 0.05,
                         'slope_source': 'default_insufficient',
                         'horizontal_shift': np.nan})
            continue

        shift = abs(lv.mean() - hv.mean())
        if shift < 0.5:
            rows.append({'transect': tid, 'slope': 0.05,
                         'slope_source': 'default_small_shift',
                         'horizontal_shift': round(shift, 2)})
        else:
            s = np.clip(tidal_range / shift, 0.01, 0.20)
            rows.append({'transect': tid, 'slope': round(s, 4),
                         'slope_source': 'empirical',
                         'horizontal_shift': round(shift, 2)})

    slopes = pd.DataFrame(rows)
    emp = slopes[slopes['slope_source'] == 'empirical']
    print(f"\n  Empirical: {len(emp)}/{len(slopes)} transects")
    if len(emp) > 0:
        print(f"  Slope range : {emp['slope'].min():.4f} - {emp['slope'].max():.4f}")
        print(f"  Median slope: {emp['slope'].median():.4f}")

    out = os.path.join(OUT_DIR, "beach_slopes_kalido.csv")
    safe_write_csv(slopes, out)
    print(f"  [OK] -> {out}")
    return slopes


# =============================================================
# STAGE 5: Apply tidal correction
# =============================================================
def apply_tidal_correction(tide_sat_df, slopes):
    """
    S_corrected = S_observed - (tide / slope)
    Produces corrected chainage CSV for pipeline.
    """
    print("\n" + "=" * 60)
    print("STAGE 5: Apply tidal correction")
    print("=" * 60)

    chainage = pd.read_csv(CHAINAGE_FILE)
    transect_col = chainage.columns[0]
    date_cols = chainage.columns[1:]

    tide_dict  = dict(zip(tide_sat_df['date'], tide_sat_df['tide_m']))
    slope_dict = dict(zip(slopes['transect'], slopes['slope']))

    corrected = chainage.copy()
    n_corrections = 0

    for dc in date_cols:
        date_str = str(dc)[:10]
        tide = tide_dict.get(date_str, np.nan)
        if np.isnan(tide):
            continue
        for idx, row in corrected.iterrows():
            tid = row[transect_col]
            slope = slope_dict.get(tid, 0.05)
            if pd.notna(row[dc]) and slope > 0:
                corrected.at[idx, dc] = float(row[dc]) - tide / slope
                n_corrections += 1

    out = os.path.join(OUT_DIR, "chainage_tide_corrected.csv")
    safe_write_csv(corrected, out)

    # Noise comparison
    orig_vals = chainage[date_cols].astype(float).values
    corr_vals = corrected[date_cols].astype(float).values
    orig_sd = np.nanstd(np.diff(orig_vals, axis=1))
    corr_sd = np.nanstd(np.diff(corr_vals, axis=1))

    print(f"\n  Corrections applied: {n_corrections:,}")
    print(f"\n  Noise comparison (step sd):")
    print(f"    Original : {orig_sd:.3f} m")
    print(f"    Corrected: {corr_sd:.3f} m")
    print(f"    Reduction: {orig_sd - corr_sd:.3f} m ({(orig_sd-corr_sd)/orig_sd*100:.1f}%)")

    med_slope = slopes['slope'].median()
    print(f"\n  Example corrections (median slope = {med_slope:.3f}):")
    print(f"    tide +0.15 m -> removes {0.15/med_slope:+.1f} m landward shift")
    print(f"    tide -0.15 m -> removes {-0.15/med_slope:+.1f} m seaward shift")
    print(f"  [OK] -> {out}")
    return corrected


# =============================================================
# STAGE 6: Tide block features for pipeline
# =============================================================
def create_tide_blocks(tide_df):
    if tide_df is None:
        print("\n  [SKIP] No hourly data for block features")
        return None

    print("\n" + "=" * 60)
    print("STAGE 6: Tide 3-month block features")
    print("=" * 60)

    SEASON = 3
    df = tide_df.copy()
    df['year']  = df['time'].dt.year
    df['month'] = df['time'].dt.month
    df['block_idx'] = (df['year'] * 12 + df['month'] - 1) // SEASON

    blocks = df.groupby('block_idx').agg(
        tide_range    = ('tide_m', lambda x: x.max() - x.min()),
        tide_std      = ('tide_m', 'std'),
        tide_mean     = ('tide_m', 'mean'),
        extreme_high  = ('tide_m', lambda x: (x > x.quantile(0.95)).sum() / 24),
    ).reset_index()

    out = os.path.join(OUT_DIR, "tide_3mo_blocks.csv")
    safe_write_csv(blocks, out)
    print(f"  Blocks: {len(blocks)}")
    print(f"  [OK] -> {out}")
    return blocks


# =============================================================
# STAGE 7: Summary
# =============================================================
def save_summary(best_orbit, confidence, tide_sat_df, slopes,
                 tide_blocks, original_sd, corrected_sd):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    emp = slopes[slopes['slope_source'] == 'empirical']
    reduction = original_sd - corrected_sd
    pct = (reduction / original_sd) * 100

    summary = {
        'sentinel': 'Sentinel-1 SAR',
        'detected_orbit': best_orbit,
        'orbit_confidence': confidence,
        'tide_source': 'UHSLC Colombo station 115',
        'satellite_dates': len(tide_sat_df),
        'original_step_sd_m': round(float(original_sd), 3),
        'corrected_step_sd_m': round(float(corrected_sd), 3),
        'noise_reduction_m': round(float(reduction), 3),
        'noise_reduction_pct': round(float(pct), 1),
        'median_slope': round(float(slopes['slope'].median()), 4),
        'empirical_slope_count': int(len(emp)),
        'default_slope_count': int(len(slopes) - len(emp)),
        'tide_blocks': int(len(tide_blocks)) if tide_blocks is not None else 0,
    }

    out = os.path.join(OUT_DIR, "tide_kalido_summary.json")
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)

    for k, v in summary.items():
        print(f"  {k}: {v}")

    print(f"\n  [OK] -> {out}")

    print("\n" + "=" * 60)
    print("PIPELINE MERGE INSTRUCTIONS")
    print("=" * 60)
    print("""
  In combine_and_prepare_kalido.py, make these changes:

  1. USE CORRECTED CHAINAGE (fixes target variable):
     CHAINAGE_FILE = 'Data/tide_kalido/chainage_tide_corrected.csv'

  2. ADD SLOPE FEATURE (per-transect):
     slopes = pd.read_csv('Data/tide_kalido/beach_slopes_kalido.csv')
     slope_dict = dict(zip(slopes['transect'], slopes['slope']))
     merged['beach_slope'] = merged['transect_id'].map(slope_dict)

  3. ADD TIDE BLOCK FEATURES (time-varying):
     tide_bl = pd.read_csv('Data/tide_kalido/tide_3mo_blocks.csv')
     merged = merged.merge(
         tide_bl[['block_idx','tide_range','tide_std','extreme_high']],
         on='block_idx', how='left')

  New features: beach_slope + tide_range + tide_std + extreme_high = 4
  Total: 27 + 4 = 31 (or + 6 runoff = 37)

  THEN re-run:
    py -3.12 feasibility_check_kalido_v2.py   <- check new R2
    py -3.12 train_kalido.py                  <- retrain
    py -3.12 tune_kalido.py                   <- re-tune
""")


# =============================================================
# MAIN
# =============================================================
if __name__ == '__main__':

    if CHAINAGE_FILE is None:
        print("[ERROR] No chainage input file found in Data/kalido/")
        print("  Checked:")
        for path in POSSIBLE_CHAINAGE_FILES:
            print(f"    - {path}")
        sys.exit(1)

    print(f"[OK] Using chainage file: {CHAINAGE_FILE}")

    # Compute original noise for comparison
    ch = pd.read_csv(CHAINAGE_FILE)
    date_cols = ch.columns[1:]
    original_sd = float(np.nanstd(np.diff(ch[date_cols].astype(float).values, axis=1)))

    # Stage 1: Download tide
    tide_df = download_uhslc_tide()

    # Stage 2: Tide at BOTH pass times
    tide_results = tide_at_satellite_dates(tide_df)

    # Stage 3: Auto-detect orbit
    best_orbit, confidence = detect_orbit_direction(tide_results)
    tide_sat_df = tide_results[best_orbit]

    # Save selected tide-at-dates
    safe_write_csv(
        tide_sat_df,
        os.path.join(OUT_DIR, "tide_at_satellite_dates.csv")
    )

    # Stage 4: Beach slopes
    slopes = estimate_beach_slope(tide_sat_df)

    # Stage 5: Tidal correction
    corrected = apply_tidal_correction(tide_sat_df, slopes)
    corrected_sd = float(np.nanstd(
        np.diff(corrected[date_cols].astype(float).values, axis=1)))

    # Stage 6: Tide block features
    tide_blocks = create_tide_blocks(tide_df)

    # Stage 7: Summary
    save_summary(best_orbit, confidence, tide_sat_df, slopes,
                 tide_blocks, original_sd, corrected_sd)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"  Detected orbit    : {best_orbit}")
    print(f"  Confidence        : {confidence}")
    print(f"  Original step sd  : {original_sd:.3f} m")
    print(f"  Corrected step sd : {corrected_sd:.3f} m")
    print(f"  Noise reduction   : {original_sd - corrected_sd:.3f} m "
          f"({(original_sd - corrected_sd)/original_sd*100:.1f}%)")
    print(f"\n  Next: update combine_and_prepare_kalido.py")