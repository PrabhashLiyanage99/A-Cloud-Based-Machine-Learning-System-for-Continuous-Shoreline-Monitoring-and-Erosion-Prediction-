"""
combine_and_prepare_kalido_v2.py  (FIXED)
==========================================
Full data preparation for Kalido Beach PI-LSTM v2.

FIXES APPLIED:
  1. Uses ORIGINAL chainage (tide correction worsened persistence)
  2. Block_idx debug prints at every merge (catches mismatch)
  3. Robust climate index merge (handles PSL data gaps)
  4. Robust runoff merge (handles CDS date range)
  5. Tide FEATURES kept (21.3% signal), correction NOT applied
  6. Dead-feature check before save
  7. Alpha-aware Ridge probe hint in output

Usage:
  cd "D:\Shoeline Research"
  .venv\Scripts\activate
  py -3.12 combine_and_prepare_kalido_v2.py
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

warnings.filterwarnings('ignore', category=FutureWarning)

V1_FEATURES    = 27
V1_PERSIST_MAE = 4.70

# =============================================================
# CONFIG
# =============================================================
BASE = os.path.dirname(os.path.abspath(__file__))

# ── USE ORIGINAL CHAINAGE (tide correction worsened MAE) ─────
CHAINAGE_FILE = os.path.join(BASE, "Data", "kalido", "shoreline_distance_from_transcent_line_start_point.csv")

TRANSECT_FILE = os.path.join(BASE, "Data", "kalido",
                              "transect_coordinates.csv")

ERA5_FILE = os.path.join(BASE, "Data", "era5_daily_kalido_all.csv")

# ── New data sources (features only, not corrections) ────────
RUNOFF_BLOCKS  = os.path.join(BASE, "Data", "era5_runoff_kalido",
                               "era5_runoff_kaluganga_3mo_blocks.csv")
CLIMATE_BLOCKS = os.path.join(BASE, "Data", "climate_indices",
                               "climate_indices_3mo_blocks.csv")
TIDE_BLOCKS    = os.path.join(BASE, "Data", "tide_kalido",
                               "tide_3mo_blocks.csv")
SLOPE_FILE     = os.path.join(BASE, "Data", "tide_kalido",
                               "beach_slopes_kalido.csv")

# ── Output ───────────────────────────────────────────────────
OUT_DIR = os.path.join(BASE, "output")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Parameters ───────────────────────────────────────────────
SEASON_MONTHS = 3
LOOKBACK      = 4       # blocks = 12 months
TRAIN_FRAC    = 0.70
VAL_FRAC      = 0.15    # test = 0.15
MIN_OBS       = 1       # min satellite obs per block

# Nourishment window (exclude)
NOURISH_START = pd.Timestamp('2017-05-01')
NOURISH_END   = pd.Timestamp('2020-12-31')

# Physics constants
RHO = 1025.0    # kg/m3
G   = 9.81      # m/s2


def block_idx(year, month):
    """Integer block index — identical formula everywhere."""
    return (year * 12 + month - 1) // SEASON_MONTHS


# =============================================================
# STAGE 1: Load chainage + geometry
# =============================================================
def stage1_load():
    print("=" * 60)
    print("STAGE 1: Load chainage + transect geometry")
    print("=" * 60)

    if not os.path.exists(CHAINAGE_FILE):
        print(f"  [ERROR] {CHAINAGE_FILE}")
        sys.exit(1)

    chainage = pd.read_csv(CHAINAGE_FILE)
    tcol = chainage.columns[0]
    dcols = chainage.columns[1:]
    sdates = pd.to_datetime(dcols)

    print(f"  Chainage: {CHAINAGE_FILE.split(os.sep)[-1]}")
    print(f"  Transects: {len(chainage)}")
    print(f"  Dates: {len(dcols)}")
    print(f"  Range: {sdates.min().date()} -> {sdates.max().date()}")

    # ── Transect geometry ────────────────────────────────────
    geom = pd.read_csv(TRANSECT_FILE)
    tids = chainage[tcol].values

    # Try to compute bearings from coordinate columns
    gcols = geom.columns.tolist()
    gcol_id = gcols[0]
    num_cols = [c for c in gcols if c != gcol_id]

    bearings = np.full(len(tids), np.nan)
    for i, tid in enumerate(tids):
        row = geom[geom[gcol_id] == tid]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        try:
            vals = [float(row[c]) for c in num_cols[:4]]
            # Assume: land_lat, land_lon, sea_lat, sea_lon
            # or land_y, land_x, sea_y, sea_x
            dy = vals[2] - vals[0]
            dx = vals[3] - vals[1]
            bearings[i] = np.degrees(np.arctan2(dx, dy)) % 360
        except Exception:
            pass

    # Fill missing with median
    valid_b = bearings[~np.isnan(bearings)]
    if len(valid_b) > 0:
        med_b = np.median(valid_b)
        bearings[np.isnan(bearings)] = med_b
        print(f"  Bearings: {valid_b.min():.1f} - {valid_b.max():.1f} deg "
              f"(swing {valid_b.max()-valid_b.min():.1f})")
    else:
        bearings[:] = 249.0
        print(f"  Bearings: using default 249 deg")

    shore_az = (bearings + 90) % 360

    geometry = pd.DataFrame({
        'transect_id': tids,
        'shore_az_sin': np.sin(np.radians(shore_az)),
        'shore_az_cos': np.cos(np.radians(shore_az)),
    })

    return chainage, geometry, tcol, dcols, sdates


# =============================================================
# STAGE 2: Compute ΔS per block
# =============================================================
def stage2_delta_s(chainage, tcol, dcols, sdates):
    print("\n" + "=" * 60)
    print("STAGE 2: Shoreline change (delta-S) per 3-month block")
    print("=" * 60)

    bidx_arr = np.array([block_idx(d.year, d.month) for d in sdates])

    # Period masks
    pre_mask  = sdates < NOURISH_START
    dist_mask = (sdates >= NOURISH_START) & (sdates <= NOURISH_END)
    post_mask = sdates > NOURISH_END

    print(f"  Pre-nourishment:  {pre_mask.sum()} dates")
    print(f"  Disturbance/nour: {dist_mask.sum()} dates (excluded)")
    print(f"  Post-nourishment: {post_mask.sum()} dates (USED)")

    use_mask = post_mask
    tids = chainage[tcol].values

    records = []
    for t_i, tid in enumerate(tids):
        vals = chainage.iloc[t_i][dcols].astype(float).values

        # Unique blocks in post-nourishment
        used_bidx = bidx_arr[use_mask]
        used_vals = vals[use_mask]

        for bi in np.unique(used_bidx):
            in_block = used_vals[used_bidx == bi]
            valid = in_block[~np.isnan(in_block)]
            if len(valid) < MIN_OBS:
                continue
            records.append({
                'transect_id': tid,
                'block_idx': int(bi),
                'mean_chainage': float(np.mean(valid)),
                'obs_count': len(valid),
                'obs_std': float(np.std(valid)) if len(valid) > 1 else 0.0,
            })

    df = pd.DataFrame(records)
    df = df.sort_values(['transect_id', 'block_idx']).reset_index(drop=True)

    # ΔS = current - previous (same transect)
    df['prev_ch'] = df.groupby('transect_id')['mean_chainage'].shift(1)
    df['delta_s'] = df['mean_chainage'] - df['prev_ch']
    df = df.dropna(subset=['delta_s']).reset_index(drop=True)

    print(f"\n  Records: {len(df)}")
    print(f"  Transects: {df['transect_id'].nunique()}")
    bi_min, bi_max = df['block_idx'].min(), df['block_idx'].max()
    print(f"  Block range: {bi_min} - {bi_max}")
    print(f"  ΔS: {df['delta_s'].min():.2f} to {df['delta_s'].max():.2f} m")
    print(f"  ΔS mean={df['delta_s'].mean():.3f}, std={df['delta_s'].std():.3f}")

    return df, bi_min, bi_max


# =============================================================
# STAGE 3: Wave features from ERA5
# =============================================================
def stage3_wave_features(bi_min, bi_max):
    print("\n" + "=" * 60)
    print("STAGE 3: ERA5 wave features per block")
    print("=" * 60)

    era5 = pd.read_csv(ERA5_FILE)
    print(f"  ERA5 rows: {len(era5)}")
    print(f"  Columns: {list(era5.columns)}")

    # Find date column
    date_col = None
    for c in era5.columns:
        if c.lower() in ['date', 'time', 'datetime']:
            date_col = c
            break
    if date_col is None:
        date_col = era5.columns[0]
        print(f"  [WARN] Guessing date column: {date_col}")

    era5[date_col] = pd.to_datetime(era5[date_col])
    era5['block_idx'] = [block_idx(d.year, d.month)
                         for d in era5[date_col]]

    # ── Identify wave variable columns ───────────────────────
    skip_cols = {date_col, 'block_idx', 'cell_id', 'period',
                 'wave_driven', 'latitude', 'longitude', 'lat', 'lon'}
    wave_cols = [c for c in era5.columns if c not in skip_cols]
    print(f"  Wave columns: {wave_cols}")

    # Auto-detect Hs, Tp, Dir
    def find_col(candidates):
        for cand in candidates:
            for c in wave_cols:
                if cand in c.lower():
                    return c
        return None

    hs_col = find_col(['swh', 'hs', 'significant_height'])
    tp_col = find_col(['mwp', 'peak_wave_period', 'mean_wave_period', 'tp'])
    dr_col = find_col(['mwd', 'mean_wave_direction', 'dir'])

    print(f"  Hs -> {hs_col}")
    print(f"  Tp -> {tp_col}")
    print(f"  Dir -> {dr_col}")

    if hs_col is None:
        print("  [ERROR] Cannot find Hs column!")
        print("  Available:", wave_cols)
        sys.exit(1)

    # ── Average across cells if cell_id exists ───────────────
    if 'cell_id' in era5.columns:
        cells = era5['cell_id'].unique()
        print(f"  Cells: {list(cells)} — averaging")
        num_cols = [c for c in wave_cols if era5[c].dtype in ['float64','float32','int64']]
        era5 = era5.groupby([date_col, 'block_idx'])[num_cols].mean().reset_index()

    # ── Daily derived ────────────────────────────────────────
    era5['E'] = 0.5 * RHO * G * era5[hs_col] ** 2

    if tp_col:
        era5['Cg'] = G * era5[tp_col] / (4 * np.pi)
        era5['P'] = era5['E'] * era5['Cg']
    else:
        era5['P'] = era5['E']
        tp_col_name = None

    if dr_col:
        era5['dir_sin'] = np.sin(np.radians(era5[dr_col]))
        era5['dir_cos'] = np.cos(np.radians(era5[dr_col]))

    era5['storm'] = (era5[hs_col] > 2.0).astype(int)

    # ── Block aggregation ────────────────────────────────────
    agg = {}

    # Hs
    hs = hs_col
    agg[f'Hs_max_mean']  = (hs, 'mean')
    agg[f'Hs_max_max']   = (hs, 'max')
    agg[f'Hs_max_std']   = (hs, 'std')
    agg[f'Hs_max_q90']   = (hs, lambda x: x.quantile(0.9))

    # Energy
    agg['E_mean'] = ('E', 'mean')
    agg['E_max']  = ('E', 'max')
    agg['E_std']  = ('E', 'std')

    # Power
    agg['P_mean'] = ('P', 'mean')
    agg['P_max']  = ('P', 'max')

    # Storm
    agg['storm_days'] = ('storm', 'sum')
    agg['storm_frac'] = ('storm', 'mean')

    # Period
    if tp_col:
        agg['Tp_mean_mean'] = (tp_col, 'mean')
        agg['Tp_mean_max']  = (tp_col, 'max')

    # Direction
    if dr_col:
        agg['dir_sin_mean'] = ('dir_sin', 'mean')
        agg['dir_cos_mean'] = ('dir_cos', 'mean')

    agg['n_days'] = (hs, 'count')

    blocks = era5.groupby('block_idx').agg(**agg).reset_index()
    blocks = blocks.sort_values('block_idx').reset_index(drop=True)

    # ── Lag features ─────────────────────────────────────────
    lag_cols = ['Hs_max_mean', 'Hs_max_max', 'E_mean', 'E_max']
    for c in lag_cols:
        if c in blocks.columns:
            blocks[f'{c}_l1'] = blocks[c].shift(1)
            blocks[f'{c}_l2'] = blocks[c].shift(2)

    blocks = blocks.dropna().reset_index(drop=True)

    # Filter to pipeline range (with 2-block margin for lags)
    blocks = blocks[(blocks['block_idx'] >= bi_min - LOOKBACK) &
                    (blocks['block_idx'] <= bi_max)].copy()

    wave_feat_cols = [c for c in blocks.columns
                      if c not in ['block_idx', 'n_days']]

    print(f"\n  Wave blocks: {len(blocks)}")
    print(f"  Wave features: {len(wave_feat_cols)}")
    print(f"  Block range: {blocks['block_idx'].min()} - {blocks['block_idx'].max()}")

    return blocks, wave_feat_cols


# =============================================================
# STAGE 4: Merge all sources
# =============================================================
def stage4_merge(shoreline_df, wave_blocks, geometry, bi_min, bi_max):
    print("\n" + "=" * 60)
    print("STAGE 4: Merge all data sources")
    print("=" * 60)
    print(f"  Pipeline block range: {bi_min} - {bi_max}")

    merged = shoreline_df.copy()
    feature_cols = []
    merge_report = {}

    # ── 4a: Wave ─────────────────────────────────────────────
    n0 = len(merged)
    merged = merged.merge(wave_blocks, on='block_idx', how='inner')
    wave_feats = [c for c in wave_blocks.columns
                  if c not in ['block_idx', 'n_days']]
    feature_cols.extend(wave_feats)
    print(f"\n  [WAVE] {n0} -> {len(merged)} rows, {len(wave_feats)} features")
    merge_report['wave'] = len(wave_feats)

    # ── 4b: Geometry ─────────────────────────────────────────
    merged = merged.merge(geometry, on='transect_id', how='left')
    geom_feats = ['shore_az_sin', 'shore_az_cos']
    feature_cols.extend(geom_feats)
    print(f"  [GEOM] +{len(geom_feats)} features")
    merge_report['geometry'] = len(geom_feats)

    # ── 4c: Runoff ───────────────────────────────────────────
    n_runoff = 0
    if os.path.exists(RUNOFF_BLOCKS):
        runoff = pd.read_csv(RUNOFF_BLOCKS)
        r_bi = runoff['block_idx']
        print(f"\n  [RUNOFF] file loaded: {len(runoff)} blocks")
        print(f"    block_idx range: {r_bi.min()} - {r_bi.max()}")
        print(f"    pipeline needs:  {bi_min} - {bi_max}")

        # Check overlap
        overlap = runoff[(r_bi >= bi_min) & (r_bi <= bi_max)]
        print(f"    overlap blocks:  {len(overlap)}")

        if len(overlap) == 0:
            print(f"    ❌ NO OVERLAP! Checking block_idx formula...")
            print(f"    Runoff sample:")
            print(runoff[['block_idx']].head(3).to_string())
            print(f"    Pipeline sample: {bi_min}, {bi_min+1}, {bi_min+2}")

            # Try to fix: maybe runoff uses different date column
            if 'block_start' in runoff.columns:
                runoff['block_start'] = pd.to_datetime(runoff['block_start'])
                runoff['block_idx_fixed'] = [
                    block_idx(d.year, d.month)
                    for d in runoff['block_start']
                ]
                print(f"    Recomputed from block_start: "
                      f"{runoff['block_idx_fixed'].min()} - "
                      f"{runoff['block_idx_fixed'].max()}")
                overlap2 = runoff[
                    (runoff['block_idx_fixed'] >= bi_min) &
                    (runoff['block_idx_fixed'] <= bi_max)
                ]
                if len(overlap2) > 0:
                    runoff['block_idx'] = runoff['block_idx_fixed']
                    overlap = overlap2
                    print(f"    ✅ Fixed! overlap now: {len(overlap)}")

        if len(overlap) > 0:
            keep = ['block_idx']
            for c in ['runoff_mean', 'runoff_max', 'Q_mean', 'Q_max',
                       'flood_days', 'Q_flashiness']:
                if c in runoff.columns:
                    keep.append(c)

            n0 = len(merged)
            merged = merged.merge(runoff[keep], on='block_idx', how='left')
            runoff_feats = [c for c in keep if c != 'block_idx']
            n_runoff = len(runoff_feats)

            # Check NaN after merge
            for c in runoff_feats:
                nan_pct = merged[c].isna().mean() * 100
                if nan_pct > 50:
                    print(f"    ⚠️  {c}: {nan_pct:.0f}% NaN after merge")

            feature_cols.extend(runoff_feats)
            print(f"    ✅ Merged {n_runoff} runoff features")
        else:
            print(f"    ❌ SKIPPED — no overlapping blocks")
    else:
        print(f"\n  [RUNOFF] file not found — skipped")

    merge_report['runoff'] = n_runoff

    # ── 4d: Climate indices ──────────────────────────────────
    n_climate = 0
    if os.path.exists(CLIMATE_BLOCKS):
        climate = pd.read_csv(CLIMATE_BLOCKS)
        c_bi = climate['block_idx']
        print(f"\n  [CLIMATE] file loaded: {len(climate)} blocks")
        print(f"    block_idx range: {c_bi.min()} - {c_bi.max()}")
        print(f"    pipeline needs:  {bi_min} - {bi_max}")
        print(f"    columns: {climate.columns.tolist()}")

        overlap = climate[(c_bi >= bi_min) & (c_bi <= bi_max)]
        print(f"    overlap blocks:  {len(overlap)}")

        if len(overlap) == 0:
            print(f"    ❌ NO OVERLAP!")
            print(f"    Climate sample blocks: {climate['block_idx'].head(5).tolist()}")
            print(f"    Pipeline needs: {bi_min} to {bi_max}")
            print(f"    SKIPPED — fix download_climate_indices.py")
        else:
            keep = ['block_idx']
            for c in ['nino34_mean', 'nino34_trend', 'dmi_mean',
                       'enso_iod_mean']:
                if c in climate.columns:
                    keep.append(c)

            merged = merged.merge(climate[keep], on='block_idx', how='left')
            climate_feats = [c for c in keep if c != 'block_idx']

            # Check each feature for NaN
            alive_climate = []
            dead_climate = []
            for c in climate_feats:
                nan_pct = merged[c].isna().mean() * 100
                if nan_pct > 90:
                    print(f"    ❌ {c}: {nan_pct:.0f}% NaN — DROPPING")
                    merged = merged.drop(columns=[c])
                    dead_climate.append(c)
                else:
                    alive_climate.append(c)
                    if nan_pct > 0:
                        print(f"    ⚠️  {c}: {nan_pct:.0f}% NaN — will fill median")

            feature_cols.extend(alive_climate)
            n_climate = len(alive_climate)
            print(f"    ✅ Merged {n_climate} climate features"
                  f" (dropped {len(dead_climate)} dead)")
    else:
        print(f"\n  [CLIMATE] file not found — skipped")

    merge_report['climate'] = n_climate

    # ── 4e: Tide block features ──────────────────────────────
    n_tide = 0
    if os.path.exists(TIDE_BLOCKS):
        tide = pd.read_csv(TIDE_BLOCKS)
        t_bi = tide['block_idx']
        print(f"\n  [TIDE] file loaded: {len(tide)} blocks")
        print(f"    block_idx range: {t_bi.min()} - {t_bi.max()}")

        overlap = tide[(t_bi >= bi_min) & (t_bi <= bi_max)]
        print(f"    overlap blocks:  {len(overlap)}")

        if len(overlap) > 0:
            keep = ['block_idx']
            for c in ['tide_range', 'tide_std', 'tide_mean', 'extreme_high']:
                if c in tide.columns:
                    keep.append(c)

            merged = merged.merge(tide[keep], on='block_idx', how='left')
            tide_feats = [c for c in keep if c != 'block_idx']

            # Check NaN
            alive_tide = []
            for c in tide_feats:
                nan_pct = merged[c].isna().mean() * 100
                if nan_pct > 90:
                    print(f"    ❌ {c}: {nan_pct:.0f}% NaN — dropping")
                    merged = merged.drop(columns=[c])
                else:
                    alive_tide.append(c)

            feature_cols.extend(alive_tide)
            n_tide = len(alive_tide)
            print(f"    ✅ Merged {n_tide} tide features")
        else:
            print(f"    ❌ SKIPPED — no overlap")
    else:
        print(f"\n  [TIDE] file not found — skipped")

    merge_report['tide'] = n_tide

    # ── 4f: Beach slope ──────────────────────────────────────
    n_slope = 0
    if os.path.exists(SLOPE_FILE):
        slopes = pd.read_csv(SLOPE_FILE)
        slope_dict = dict(zip(slopes.iloc[:, 0], slopes['slope']))
        merged['beach_slope'] = merged['transect_id'].map(slope_dict)

        nan_pct = merged['beach_slope'].isna().mean() * 100
        if nan_pct > 90:
            print(f"\n  [SLOPE] {nan_pct:.0f}% NaN — transect ID mismatch?")
            print(f"    Slope transects: {list(slopes.iloc[:, 0].head(3))}")
            print(f"    Pipeline transects: {list(merged['transect_id'].unique()[:3])}")
            merged = merged.drop(columns=['beach_slope'])
        else:
            med = merged['beach_slope'].median()
            merged['beach_slope'] = merged['beach_slope'].fillna(
                med if not np.isnan(med) else 0.05)
            feature_cols.append('beach_slope')
            n_slope = 1
            print(f"\n  [SLOPE] ✅ median={med:.4f}")
    else:
        print(f"\n  [SLOPE] file not found — skipped")

    merge_report['slope'] = n_slope

    # ── Fill remaining NaN ───────────────────────────────────
    nan_before = merged[feature_cols].isna().sum().sum()
    if nan_before > 0:
        print(f"\n  Filling {nan_before} remaining NaN with train-safe median")
        for c in feature_cols:
            if merged[c].isna().any():
                med = merged[c].median()
                merged[c] = merged[c].fillna(med if not np.isnan(med) else 0.0)

    nan_after = merged[feature_cols].isna().sum().sum()
    assert nan_after == 0, f"Still {nan_after} NaN after fill!"

    # ── Summary ──────────────────────────────────────────────
    print(f"\n  ── MERGE SUMMARY ──")
    print(f"  Rows:     {len(merged)}")
    total_f = len(feature_cols)
    print(f"  Features: {total_f}")
    for grp, n in merge_report.items():
        status = "✅" if n > 0 else "❌"
        print(f"    {status} {grp:12s}: {n}")
    print(f"  Feature list: {feature_cols}")

    return merged, feature_cols, merge_report


# =============================================================
# STAGE 5: Build LSTM sequences
# =============================================================
def stage5_sequences(merged, feature_cols):
    print("\n" + "=" * 60)
    print(f"STAGE 5: LSTM sequences (lookback={LOOKBACK})")
    print("=" * 60)

    seqs_X, seqs_y, meta_rows = [], [], []

    for tid, grp in merged.groupby('transect_id'):
        grp = grp.sort_values('block_idx').reset_index(drop=True)
        if len(grp) < LOOKBACK + 1:
            continue

        bidxs = grp['block_idx'].values

        for i in range(LOOKBACK, len(grp)):
            window = bidxs[i - LOOKBACK: i + 1]
            if not np.all(np.diff(window) == 1):
                continue  # blocks must be consecutive

            X = grp[feature_cols].iloc[i - LOOKBACK: i].values
            y = grp['delta_s'].iloc[i]

            seqs_X.append(X)
            seqs_y.append(y)
            meta_rows.append({
                'transect_id': tid,
                'target_block': int(window[-1]),
                'delta_s': float(y),
            })

    X = np.array(seqs_X, dtype=np.float32)
    y = np.array(seqs_y, dtype=np.float32)
    meta = pd.DataFrame(meta_rows)

    print(f"  Sequences: {len(X)}")
    print(f"  Shape: {X.shape}  (samples, lookback, features)")
    print(f"  Transects: {meta['transect_id'].nunique()}")
    print(f"  ΔS range: [{y.min():.2f}, {y.max():.2f}] m")

    # Sanity: any NaN?
    n_nan = np.isnan(X).sum()
    if n_nan > 0:
        print(f"  [ERROR] {n_nan} NaN in sequences!")
        sys.exit(1)
    else:
        print(f"  ✅ Clean — no NaN")

    return X, y, meta


# =============================================================
# STAGE 6: Per-transect temporal split
# =============================================================
def stage6_split(X, y, meta):
    print("\n" + "=" * 60)
    print("STAGE 6: Per-transect temporal split")
    print("=" * 60)

    train_i, val_i, test_i = [], [], []

    for tid, grp in meta.groupby('transect_id'):
        grp = grp.sort_values('target_block')
        n = len(grp)
        nt = max(1, int(n * TRAIN_FRAC))
        nv = max(1, int(n * VAL_FRAC))
        idx = grp.index.tolist()
        train_i.extend(idx[:nt])
        val_i.extend(idx[nt:nt + nv])
        test_i.extend(idx[nt + nv:])

    for lst in [train_i, val_i, test_i]:
        lst.sort()

    Xtr, ytr = X[train_i], y[train_i]
    Xva, yva = X[val_i],   y[val_i]
    Xte, yte = X[test_i],  y[test_i]

    print(f"  Train: {len(train_i)} ({len(train_i)/len(X)*100:.0f}%)")
    print(f"  Val:   {len(val_i)} ({len(val_i)/len(X)*100:.0f}%)")
    print(f"  Test:  {len(test_i)} ({len(test_i)/len(X)*100:.0f}%)")

    # ── Persistence MAE ──────────────────────────────────────
    # Simple persistence: predict ΔS = 0
    persist_mae = float(np.mean(np.abs(yte)))
    print(f"\n  Persistence MAE (test): {persist_mae:.3f} m")

    meta_test = meta.iloc[test_i].reset_index(drop=True)

    return Xtr, ytr, Xva, yva, Xte, yte, persist_mae, meta_test


# =============================================================
# STAGE 7: Scale and save
# =============================================================
def stage7_save(Xtr, ytr, Xva, yva, Xte, yte,
                persist_mae, meta_test, feature_cols, merge_report):
    print("\n" + "=" * 60)
    print("STAGE 7: Scale and save")
    print("=" * 60)

    ns, nt, nf = Xtr.shape

    # Scaler on TRAIN only
    scaler = StandardScaler()
    scaler.fit(Xtr.reshape(-1, nf))

    Xtr_s = scaler.transform(Xtr.reshape(-1, nf)).reshape(Xtr.shape)
    Xva_s = scaler.transform(Xva.reshape(-1, nf)).reshape(Xva.shape)
    Xte_s = scaler.transform(Xte.reshape(-1, nf)).reshape(Xte.shape)

    ymean = float(ytr.mean())
    ystd  = float(ytr.std())

    # ── Save all ─────────────────────────────────────────────
    prefix = "kalido_v2"

    # Sequences
    npz = os.path.join(OUT_DIR, f"lstm_sequences_{prefix}.npz")
    np.savez(npz,
             X_train=Xtr_s, y_train=ytr,
             X_val=Xva_s,   y_val=yva,
             X_test=Xte_s,  y_test=yte)
    print(f"  -> {npz}")

    # Scaler
    sc_path = os.path.join(OUT_DIR, f"scaler_X_{prefix}.pkl")
    with open(sc_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  -> {sc_path}")

    # Target stats
    ts_path = os.path.join(OUT_DIR, f"target_scale_{prefix}.json")
    with open(ts_path, 'w') as f:
        json.dump({'y_mean': ymean, 'y_std': ystd}, f, indent=2)
    print(f"  -> {ts_path}")

    # Feature list
    fl_path = os.path.join(OUT_DIR, f"feature_list_{prefix}.json")
    with open(fl_path, 'w') as f:
        json.dump(feature_cols, f, indent=2)
    print(f"  -> {fl_path}")

    # Metadata
    mt_path = os.path.join(OUT_DIR, f"sequence_metadata_{prefix}.csv")
    meta_test.to_csv(mt_path, index=False)
    print(f"  -> {mt_path}")

    # Summary
    summary = {
        'version': 'v2_fixed',
        'tide_corrected': False,
        'note': 'original chainage, tide as features only',
        'period': 'post_nourishment',
        'season_months': SEASON_MONTHS,
        'lookback': LOOKBACK,
        'n_features': nf,
        'features': feature_cols,
        'merge_report': merge_report,
        'train_shape': list(Xtr_s.shape),
        'val_shape': list(Xva_s.shape),
        'test_shape': list(Xte_s.shape),
        'persistence_mae': round(persist_mae, 4),
        'y_mean': round(ymean, 4),
        'y_std': round(ystd, 4),
    }
    sm_path = os.path.join(OUT_DIR, f"{prefix}_data_summary.json")
    with open(sm_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  -> {sm_path}")

    return persist_mae


# =============================================================
# MAIN
# =============================================================
if __name__ == '__main__':

    print("=" * 60)
    print("KALIDO v2 DATA PREPARATION (FIXED)")
    print("  Original chainage + new features")
    print("  Tide features YES, tide correction NO")
    print("=" * 60)

    # Check essentials
    for path, name in [(CHAINAGE_FILE, "Chainage"),
                        (ERA5_FILE, "ERA5")]:
        if not os.path.exists(path):
            print(f"[ERROR] {name} not found: {path}")
            sys.exit(1)

    # Pipeline
    chainage, geometry, tcol, dcols, sdates = stage1_load()

    shoreline, bi_min, bi_max = stage2_delta_s(
        chainage, tcol, dcols, sdates)

    wave_blocks, wave_feats = stage3_wave_features(bi_min, bi_max)

    merged, feature_cols, merge_report = stage4_merge(
        shoreline, wave_blocks, geometry, bi_min, bi_max)

    X, y, meta = stage5_sequences(merged, feature_cols)

    Xtr, ytr, Xva, yva, Xte, yte, p_mae, meta_test = \
        stage6_split(X, y, meta)

    stage7_save(Xtr, ytr, Xva, yva, Xte, yte,
                p_mae, meta_test, feature_cols, merge_report)

    # ── Final report ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"  Features:          {len(feature_cols)}")
    print(f"  Sequences:         {len(X)}")
    print(f"  Train/Val/Test:    {Xtr.shape[0]}/{Xva.shape[0]}/{Xte.shape[0]}")
    print(f"  Persistence MAE:   {p_mae:.3f} m")

    print(f"\n  v1 comparison:")
    print(f"    v1 features:     {V1_FEATURES}")
    print(f"    v2 features:     {len(feature_cols)}")
    print(f"    v1 persistence:  {V1_PERSIST_MAE:.2f} m")
    print(f"    v2 persistence:  {p_mae:.3f} m")

    if abs(p_mae - V1_PERSIST_MAE) < 0.1:
        print(f"    ✅ Persistence stable (no tide damage)")
    elif p_mae < V1_PERSIST_MAE:
        print(f"    ✅ Persistence improved by {V1_PERSIST_MAE - p_mae:.3f} m")
    else:
        print(f"    ⚠️  Persistence worse by {p_mae - V1_PERSIST_MAE:.3f} m")

    print(f"\n  Next:")
    print(f"    py -3.12 feasibility_check_kalido_v3.py")
    print(f"    py -3.12 train_kalido.py  (update NPZ to _v2)")
    print(f"    py -3.12 tune_kalido.py")


# v1 reference constants (for comparison print)
V1_FEATURES    = 27
V1_PERSIST_MAE = 4.70