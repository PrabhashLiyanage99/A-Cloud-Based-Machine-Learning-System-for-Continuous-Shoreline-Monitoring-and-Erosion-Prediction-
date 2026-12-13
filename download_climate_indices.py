"""
Download ENSO (Nino 3.4) and IOD (Dipole Mode Index) climate indices.
Aggregate to 3-month blocks for Kalido pipeline merge.

DATA SOURCES (free, no registration, instant download):

  1. ENSO Nino 3.4:  NOAA PSL — HadISST1.1 based
     https://psl.noaa.gov/data/timeseries/month/Nino34/
     Monthly SST anomaly, 1870–present

  2. IOD DMI:  NOAA PSL — HadISST1.1 based
     https://psl.noaa.gov/gcos_wgsp/Timeseries/DMI/
     Monthly SST gradient, 1870–present

WHY THESE MATTER FOR KALIDO:
  - El Nino years: Indian Ocean wave patterns change
  - IOD positive: stronger waves on Sri Lanka west coast
  - Both operate on seasonal timescale = matches 3-month blocks
  - Sri Lanka west coast is strongly affected by both ENSO and IOD

OUTPUT FILES:
  Data/climate_indices/
    nino34_monthly.csv           raw monthly Nino 3.4
    dmi_monthly.csv              raw monthly DMI
    climate_indices_monthly.csv  combined monthly
    climate_indices_3mo_blocks.csv  pipeline-ready block features
    climate_indices_summary.json

Usage:
  cd "D:\Shoeline Research"
  .venv\Scripts\activate
  py -3.12 download_climate_indices.py
"""

import os, sys, json
import numpy as np
import pandas as pd
import requests
from io import StringIO

# ── paths ────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "Data", "climate_indices")
os.makedirs(OUT_DIR, exist_ok=True)

# ── data URLs ────────────────────────────────────────────────
# NOAA CPC ASCII format for Nino 3.4 and PSL text for DMI
NINO34_URLS = [
    "https://www.cpc.ncep.noaa.gov/data/indices/ersst5.nino.mth.81-10.ascii",
    "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/detrend.nino34.ascii.txt",
]
DMI_URLS = [
    "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
    "https://www.esrl.noaa.gov/psd/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
]

# Missing value flag in PSL data
MISSING = -99.99


# =============================================================
# HELPER: Parse PSL fixed-width format
# =============================================================
def parse_psl_format(text, var_name):
    """
    PSL format:
      Line 1: start_year end_year
      Lines 2+: year  jan  feb  mar ... dec
      Last line: -99.99 (or similar end marker)

    Returns DataFrame with columns: [year, month, var_name]
    """
    lines = text.strip().split('\n')

    # First line: year range
    first_line = lines[0].strip().split()
    start_year = int(first_line[0])
    end_year = int(first_line[1])
    print(f"    Data range: {start_year} - {end_year}")

    rows = []
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) < 2:
            continue

        try:
            year = int(parts[0])
        except ValueError:
            continue

        if year < 1900 or year > 2100:
            continue

        for m_idx, val_str in enumerate(parts[1:13], start=1):
            try:
                val = float(val_str)
            except ValueError:
                val = np.nan

            if val <= MISSING + 1:  # treat -99.99 and below as missing
                val = np.nan

            rows.append({
                'year': year,
                'month': m_idx,
                'date': pd.Timestamp(year, m_idx, 1),
                var_name: val,
            })

    df = pd.DataFrame(rows)
    df = df.dropna(subset=[var_name])
    return df


def parse_cpc_nino34(text):
    """Parse NOAA CPC monthly Nino 3.4 ASCII into a tidy DataFrame."""
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('YR') or line.startswith('YEAR'):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            year = int(parts[0])
            month = int(parts[1])
        except ValueError:
            continue
        if year < 1900 or year > 2100:
            continue
        values = parts[2:]
        if len(values) < 8:
            continue
        try:
            nino34 = float(values[-1])
        except ValueError:
            continue
        rows.append({
            'year': year,
            'month': month,
            'date': pd.Timestamp(year, month, 1),
            'nino34': nino34,
        })

    df = pd.DataFrame(rows)
    df = df.dropna(subset=['nino34'])
    return df


# =============================================================
# STAGE 1: Download Nino 3.4
# =============================================================
def download_nino34():
    csv_path = os.path.join(OUT_DIR, "nino34_monthly.csv")
    if os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} already exists")
        return pd.read_csv(csv_path, parse_dates=['date'])

    print("=" * 60)
    print("STAGE 1: Download ENSO Nino 3.4 index")
    print("=" * 60)
    print(f"  Source: NOAA CPC / PSL")
    print(f"  URL: {NINO34_URLS[0]}")

    resp = None
    last_error = None
    for url in NINO34_URLS:
        try:
            print(f"    Trying: {url}")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            break
        except requests.exceptions.RequestException as e:
            last_error = e
            continue

    if resp is None or not resp.ok:
        print(f"\n  [ERROR] Download failed: {last_error}")
        print("  Try manual download from:")
        for url in NINO34_URLS:
            print(f"    {url}")
        return None

    if 'nino3.4' in resp.text.lower() or 'nino3.4' in resp.text.lower():
        df = parse_cpc_nino34(resp.text)
    else:
        df = parse_psl_format(resp.text, 'nino34')

    df.to_csv(csv_path, index=False)
    print(f"\n  Records: {len(df)}")
    print(f"  Date range: {df['date'].min()} -> {df['date'].max()}")
    print(f"  Nino3.4 range: {df['nino34'].min():.2f} -> {df['nino34'].max():.2f}")
    print(f"  Mean: {df['nino34'].mean():.3f}, Std: {df['nino34'].std():.3f}")

    # Quick ENSO phase summary
    el_nino = (df['nino34'] > 0.5).sum()
    la_nina = (df['nino34'] < -0.5).sum()
    neutral = len(df) - el_nino - la_nina
    print(f"\n  El Nino months (>+0.5): {el_nino} ({el_nino/len(df)*100:.0f}%)")
    print(f"  La Nina months (<-0.5): {la_nina} ({la_nina/len(df)*100:.0f}%)")
    print(f"  Neutral:                {neutral} ({neutral/len(df)*100:.0f}%)")
    print(f"  [OK] -> {csv_path}")
    return df


# =============================================================
# STAGE 2: Download IOD DMI
# =============================================================
def download_dmi():
    csv_path = os.path.join(OUT_DIR, "dmi_monthly.csv")
    if os.path.exists(csv_path):
        print(f"[SKIP] {csv_path} already exists")
        return pd.read_csv(csv_path, parse_dates=['date'])

    print("\n" + "=" * 60)
    print("STAGE 2: Download IOD Dipole Mode Index")
    print("=" * 60)
    print(f"  Source: NOAA PSL")
    print(f"  URL: {DMI_URLS[0]}")

    resp = None
    last_error = None
    for url in DMI_URLS:
        try:
            print(f"    Trying: {url}")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            break
        except requests.exceptions.RequestException as e:
            last_error = e
            continue

    if resp is None or not resp.ok:
        print(f"\n  [ERROR] Download failed: {last_error}")
        print("  Try manual download from:")
        for url in DMI_URLS:
            print(f"    {url}")
        return None

    df = parse_psl_format(resp.text, 'dmi')

    df.to_csv(csv_path, index=False)
    print(f"\n  Records: {len(df)}")
    print(f"  Date range: {df['date'].min()} -> {df['date'].max()}")
    print(f"  DMI range: {df['dmi'].min():.2f} -> {df['dmi'].max():.2f}")
    print(f"  Mean: {df['dmi'].mean():.3f}, Std: {df['dmi'].std():.3f}")

    # IOD phase summary
    pos_iod = (df['dmi'] > 0.4).sum()
    neg_iod = (df['dmi'] < -0.4).sum()
    neutral = len(df) - pos_iod - neg_iod
    print(f"\n  Positive IOD (>+0.4): {pos_iod} ({pos_iod/len(df)*100:.0f}%)")
    print(f"  Negative IOD (<-0.4): {neg_iod} ({neg_iod/len(df)*100:.0f}%)")
    print(f"  Neutral:              {neutral} ({neutral/len(df)*100:.0f}%)")
    print(f"  [OK] -> {csv_path}")
    return df


# =============================================================
# STAGE 3: Combine and create derived features
# =============================================================
def combine_indices(nino_df, dmi_df):
    print("\n" + "=" * 60)
    print("STAGE 3: Combine ENSO + IOD indices")
    print("=" * 60)

    # Merge on year + month
    combined = nino_df[['year', 'month', 'date', 'nino34']].merge(
        dmi_df[['year', 'month', 'dmi']],
        on=['year', 'month'],
        how='outer'
    ).sort_values('date').reset_index(drop=True)

    # Fill missing dates
    combined['date'] = pd.to_datetime(
        combined[['year', 'month']].assign(day=1))

    # Derived features
    # ENSO phase categorical
    combined['enso_phase'] = 'neutral'
    combined.loc[combined['nino34'] > 0.5, 'enso_phase'] = 'el_nino'
    combined.loc[combined['nino34'] < -0.5, 'enso_phase'] = 'la_nina'

    # IOD phase categorical
    combined['iod_phase'] = 'neutral'
    combined.loc[combined['dmi'] > 0.4, 'iod_phase'] = 'positive'
    combined.loc[combined['dmi'] < -0.4, 'iod_phase'] = 'negative'

    # Interaction: ENSO x IOD compound events
    # Positive IOD + El Nino = strongest impact on Indian Ocean waves
    combined['enso_iod_interaction'] = combined['nino34'] * combined['dmi']

    csv_path = os.path.join(OUT_DIR, "climate_indices_monthly.csv")
    combined.to_csv(csv_path, index=False)

    # Correlation between ENSO and IOD
    valid = combined.dropna(subset=['nino34', 'dmi'])
    corr = valid['nino34'].corr(valid['dmi'])
    print(f"\n  Combined records: {len(combined)}")
    print(f"  Date range: {combined['date'].min()} -> {combined['date'].max()}")
    print(f"  ENSO-IOD correlation: r = {corr:.3f}")
    print(f"    (positive = El Nino tends to co-occur with positive IOD)")

    # Kalido period (2016 onwards)
    kalido = combined[combined['year'] >= 2016]
    print(f"\n  Kalido period (2016+): {len(kalido)} months")
    if len(kalido) > 0:
        print(f"    Nino3.4: {kalido['nino34'].min():.2f} -> {kalido['nino34'].max():.2f}")
        print(f"    DMI:     {kalido['dmi'].min():.2f} -> {kalido['dmi'].max():.2f}")
        phase_counts = kalido['enso_phase'].value_counts()
        for phase, count in phase_counts.items():
            print(f"    ENSO {phase}: {count} months")

    print(f"  [OK] -> {csv_path}")
    return combined


# =============================================================
# STAGE 4: Aggregate to 3-month blocks
# =============================================================
def create_block_features(combined):
    """
    Same integer block arithmetic as pipeline:
      block_idx = (year*12 + month-1) // 3
    """
    print("\n" + "=" * 60)
    print("STAGE 4: Aggregate to 3-month blocks")
    print("=" * 60)

    SEASON = 3
    df = combined.copy()
    df['block_idx'] = (df['year'] * 12 + df['month'] - 1) // SEASON

    blocks = df.groupby('block_idx').agg(
        # Block timing
        block_start=('date', 'min'),

        # ENSO features
        nino34_mean=('nino34', 'mean'),
        nino34_max=('nino34', 'max'),
        nino34_min=('nino34', 'min'),
        nino34_trend=('nino34', lambda x: x.iloc[-1] - x.iloc[0]
                      if len(x) >= 2 else 0),

        # IOD features
        dmi_mean=('dmi', 'mean'),
        dmi_max=('dmi', 'max'),
        dmi_min=('dmi', 'min'),

        # Interaction
        enso_iod_mean=('enso_iod_interaction', 'mean'),

        # Phase flags (fraction of months in active phase)
        el_nino_frac=('enso_phase',
                      lambda x: (x == 'el_nino').mean()),
        la_nina_frac=('enso_phase',
                      lambda x: (x == 'la_nina').mean()),
        iod_pos_frac=('iod_phase',
                      lambda x: (x == 'positive').mean()),
    ).reset_index()

    # Select most useful features for model
    # (avoid too many correlated features — pick 4-5 key ones)
    feature_cols = ['block_idx', 'nino34_mean', 'nino34_trend',
                    'dmi_mean', 'enso_iod_mean']

    blocks_slim = blocks[feature_cols].copy()

    # Save full and slim versions
    full_path = os.path.join(OUT_DIR, "climate_indices_3mo_blocks_full.csv")
    slim_path = os.path.join(OUT_DIR, "climate_indices_3mo_blocks.csv")
    blocks.to_csv(full_path, index=False)
    blocks_slim.to_csv(slim_path, index=False)

    print(f"  Total blocks: {len(blocks)}")
    print(f"  Block range: {blocks['block_start'].iloc[0]}"
          f" -> {blocks['block_start'].iloc[-1]}")

    # Kalido-period blocks (2016+, block_idx >= (2016*12 + 0) // 3 = 8064)
    kalido_start = (2016 * 12 + 0) // SEASON
    kalido_blocks = blocks[blocks['block_idx'] >= kalido_start]
    print(f"\n  Kalido-period blocks (2016+): {len(kalido_blocks)}")
    if len(kalido_blocks) > 0:
        print(f"    nino34_mean range: "
              f"{kalido_blocks['nino34_mean'].min():.2f} -> "
              f"{kalido_blocks['nino34_mean'].max():.2f}")
        print(f"    dmi_mean range:    "
              f"{kalido_blocks['dmi_mean'].min():.2f} -> "
              f"{kalido_blocks['dmi_mean'].max():.2f}")

    print(f"\n  Features for pipeline (slim): {list(blocks_slim.columns[1:])}")
    print(f"  [OK] -> {slim_path}")
    print(f"  [OK] -> {full_path} (all features)")
    return blocks, blocks_slim


# =============================================================
# STAGE 5: Sri Lanka impact analysis
# =============================================================
def analyze_sri_lanka_impact(combined):
    """
    Show how ENSO and IOD relate to Sri Lanka wave climate.
    """
    print("\n" + "=" * 60)
    print("STAGE 5: Sri Lanka wave impact analysis")
    print("=" * 60)

    # SW monsoon months (May-Sep) — main wave driver for Kalido
    sw = combined[combined['month'].isin([5, 6, 7, 8, 9])].copy()

    print("\n  During SW monsoon (May-Sep) when Kalido waves are strongest:")
    print()

    # ENSO effect on SW monsoon
    for phase in ['el_nino', 'neutral', 'la_nina']:
        subset = sw[sw['enso_phase'] == phase]
        if len(subset) > 0:
            print(f"    ENSO {phase:10s}: mean Nino3.4 = {subset['nino34'].mean():+.2f}"
                  f"  ({len(subset)} months)")

    print()
    print("  Literature says:")
    print("    El Nino  -> weaker SW monsoon -> LESS wave energy at Kalido")
    print("    La Nina  -> stronger SW monsoon -> MORE wave energy at Kalido")
    print("    Pos IOD  -> complex, but generally MORE waves on west coast")
    print()

    # IOD effect
    for phase in ['positive', 'neutral', 'negative']:
        subset = sw[sw['iod_phase'] == phase]
        if len(subset) > 0:
            print(f"    IOD {phase:10s}: mean DMI = {subset['dmi'].mean():+.2f}"
                  f"  ({len(subset)} months)")

    print()
    print("  These indices modulate the monsoon wave climate that")
    print("  drives Kalido shoreline change — adding them as features")
    print("  gives the model seasonal context beyond raw wave stats.")


# =============================================================
# STAGE 6: Summary
# =============================================================
def save_summary(combined, blocks_slim):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    valid = combined.dropna(subset=['nino34', 'dmi'])

    summary = {
        'data_sources': {
            'nino34': 'NOAA PSL HadISST1.1 Nino 3.4',
            'dmi': 'NOAA PSL HadISST1.1 DMI',
        },
        'total_months': len(combined),
        'date_range': f"{combined['date'].min()} to {combined['date'].max()}",
        'enso_iod_correlation': round(float(valid['nino34'].corr(valid['dmi'])), 3),
        'features_for_pipeline': list(blocks_slim.columns[1:]),
        'n_features': len(blocks_slim.columns) - 1,
        'total_blocks': len(blocks_slim),
    }

    out = os.path.join(OUT_DIR, "climate_indices_summary.json")
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    for k, v in summary.items():
        print(f"  {k}: {v}")

    print(f"\n  [OK] -> {out}")

    print("\n" + "=" * 60)
    print("PIPELINE MERGE INSTRUCTIONS")
    print("=" * 60)
    print("""
  In combine_and_prepare_kalido.py, after wave block features:

    climate = pd.read_csv('Data/climate_indices/climate_indices_3mo_blocks.csv')
    merged = wave_blocks.merge(climate, on='block_idx', how='left')

  New features (4):
    nino34_mean       — 3-month mean ENSO index
    nino34_trend      — ENSO trend within block (warming/cooling)
    dmi_mean          — 3-month mean IOD index
    enso_iod_mean     — interaction (compound events)

  Total pipeline features:
    27 (wave) + 4 (climate) = 31
    + 4 (tide/slope) = 35
    + 6 (runoff) = 41

  THEN re-run:
    py -3.12 feasibility_check_kalido_v2.py
    py -3.12 train_kalido.py
    py -3.12 tune_kalido.py
""")


# =============================================================
# MAIN
# =============================================================
if __name__ == '__main__':

    # Stage 1: ENSO
    nino_df = download_nino34()
    if nino_df is None:
        print("[FATAL] Cannot proceed without Nino 3.4 data")
        sys.exit(1)

    # Stage 2: IOD
    dmi_df = download_dmi()
    if dmi_df is None:
        print("[FATAL] Cannot proceed without DMI data")
        sys.exit(1)

    # Stage 3: Combine
    combined = combine_indices(nino_df, dmi_df)

    # Stage 4: 3-month blocks
    blocks_full, blocks_slim = create_block_features(combined)

    # Stage 5: Sri Lanka impact
    analyze_sri_lanka_impact(combined)

    # Stage 6: Summary
    save_summary(combined, blocks_slim)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"  Features ready: nino34_mean, nino34_trend, dmi_mean, enso_iod_mean")
    print(f"  Merge on: block_idx")
    print(f"  Next: merge into pipeline and re-run feasibility check")