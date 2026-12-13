# ============================================================
# FIXED VERSION: Method 3 - Window-based Aggregation
# Fix: Per-transect chainage normalization (absolute value wenuwata,
# transect ekage baseline eken deviation ekak predict karanawa)
# Meken siyalu transects walata comparable scale ekak enawa,
# model ekata generalize wenna lesi wenawa.
# ============================================================

import pandas as pd
import numpy as np
import os
import joblib

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
LOOKBACK_WINDOW = 4
FEATURE_COLS = ["Hs", "Tp", "Dir", "wind_speed", "wind_dir"]
ERA5_FILE = r"D:\Shoeline Research\Data\ALL_transects_era5_combined_FINAL.csv"
SHORELINE_DIR = r"D:\Shoeline Research\Data\usa_TX_0015_timeseries"
OUTPUT_DIR = r"D:\Shoeline Research\output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# STEP 1: ERA5 monthly data load karanna
# ------------------------------------------------------------
era5_df = pd.read_csv(ERA5_FILE)
era5_df["dates"] = pd.to_datetime(era5_df["dates"])
era5_df = era5_df.sort_values(["transect_id", "dates"]).reset_index(drop=True)

print(f"ERA5 data: {len(era5_df)} rows, {era5_df['transect_id'].nunique()} transects")


# ------------------------------------------------------------
# STEP 2: Shoreline observation files load karanna
# ------------------------------------------------------------
def load_all_shoreline_files(folder_path):
    all_dfs = []
    for fname in sorted(os.listdir(folder_path)):
        if not fname.endswith(".csv"):
            continue
        transect_id = fname.replace(".csv", "")
        df = pd.read_csv(os.path.join(folder_path, fname))
        df.columns = [c.strip() for c in df.columns]
        date_col = [c for c in df.columns if "date" in c.lower()][0]
        chainage_col = [c for c in df.columns if "chainage" in c.lower()][0]
        df = df.rename(columns={date_col: "dates", chainage_col: "chainage"})
        df["dates"] = pd.to_datetime(df["dates"], utc=True).dt.tz_localize(None)
        df["transect_id"] = transect_id
        all_dfs.append(df[["transect_id", "dates", "chainage"]])
    return pd.concat(all_dfs, ignore_index=True)


shoreline_df = load_all_shoreline_files(SHORELINE_DIR)
shoreline_df = shoreline_df.sort_values(["transect_id", "dates"]).reset_index(drop=True)

print(f"Shoreline data: {len(shoreline_df)} observations, "
      f"{shoreline_df['transect_id'].nunique()} transects")


# ------------------------------------------------------------
# ⭐ FIX: STEP 3 - Per-transect chainage normalization
# ------------------------------------------------------------
# Ovoge issue eka: transect ekakin ekakata chainage baseline eka
# wenas wenawa (e.g. transect A: 60-140m, transect B: 200-350m).
# Absolute value predict karanna hadaddi model ekata confuse wenawa.
#
# Fix eka: Transect ekaka mean/std eken normalize karala,
# "baseline eken kochchara wenas welada" kiyana anomaly ekak
# predict karanawa - meka siyalu transects walata comparable.

transect_stats = shoreline_df.groupby("transect_id")["chainage"].agg(
    ["mean", "std"]
).rename(columns={"mean": "transect_mean", "std": "transect_std"})

# std eka 0 unoth (single observation wage) divide-by-zero wenna
# ida notabaganna, minimum value ekak dammannna
transect_stats["transect_std"] = transect_stats["transect_std"].replace(0, np.nan)
transect_stats["transect_std"] = transect_stats["transect_std"].fillna(
    transect_stats["transect_std"].mean()
)

shoreline_df = shoreline_df.merge(transect_stats, on="transect_id", how="left")
shoreline_df["chainage_normalized"] = (
    (shoreline_df["chainage"] - shoreline_df["transect_mean"])
    / shoreline_df["transect_std"]
)

print("\nPer-transect normalization stats (first 5):")
print(transect_stats.head())

# Meka pasuwa inverse-transform karanna save karanna ona
transect_stats.to_csv(f"{OUTPUT_DIR}/transect_stats.csv")


# ------------------------------------------------------------
# STEP 4: Window-based sequence builder (chainage_normalized target widiyata)
# ------------------------------------------------------------
def build_sequences(era5_df, shoreline_df, feature_cols, window=LOOKBACK_WINDOW):
    X_list, y_list, meta_list = [], [], []

    for transect_id, group in shoreline_df.groupby("transect_id"):
        era5_t = era5_df[era5_df["transect_id"] == transect_id].sort_values("dates")
        if era5_t.empty:
            continue

        era5_t = era5_t.set_index("dates")

        for _, row in group.iterrows():
            obs_date = row["dates"]
            target = row["chainage_normalized"]   # ⭐ normalized target
            raw_chainage = row["chainage"]

            available_months = era5_t.index[era5_t.index <= obs_date]
            if len(available_months) < window:
                continue

            end_month = available_months[-1]
            window_months = available_months[-window:]
            seq = era5_t.loc[window_months, feature_cols].values

            if np.isnan(seq).any() or np.isnan(target):
                continue

            X_list.append(seq)
            y_list.append(target)
            meta_list.append({
                "transect_id": transect_id,
                "obs_date": obs_date,
                "sequence_end_month": end_month,
                "sequence_start_month": window_months[0],
                "raw_chainage": raw_chainage,          # verification sadaha
                "transect_mean": row["transect_mean"],
                "transect_std": row["transect_std"],
            })

    X = np.array(X_list)
    y = np.array(y_list)
    meta_df = pd.DataFrame(meta_list)
    return X, y, meta_df


X, y, meta_df = build_sequences(era5_df, shoreline_df, FEATURE_COLS, LOOKBACK_WINDOW)

print(f"\nBuilt {X.shape[0]} sequences")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape} (per-transect normalized)")


# ------------------------------------------------------------
# STEP 5: Feature scaling (X features - global scaling, this is fine
# because wave/wind physics is comparable across the coast)
# ------------------------------------------------------------
from sklearn.preprocessing import StandardScaler

n_samples, window, n_features = X.shape
X_reshaped = X.reshape(-1, n_features)

scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X_reshaped).reshape(n_samples, window, n_features)

# ⭐ y eka apata dan e-scale karala (chainage_normalized) - 
# aye StandardScaler ekak danna ona na, transect_stats eken 
# eliyata gannna puluwan

y_final = y  # already per-transect normalized


# ------------------------------------------------------------
# ⭐ FIX: STEP 6 - Stratified temporal split (transect balance ekak
# tikak nikan chronological split ekata wada hodai)
# ------------------------------------------------------------
# Siyalu transects walin samana proportion ekak Train/Val/Test
# ta yanawa kiyala confirm karanna - meken Val/Test eke "unfair"
# transect distribution ekak enne na.

meta_df = meta_df.reset_index(drop=True)

train_idx_list, val_idx_list, test_idx_list = [], [], []

for transect_id, group in meta_df.groupby("transect_id"):
    group_sorted = group.sort_values("obs_date")
    n = len(group_sorted)
    if n < 5:
        # observations podi nam siyalla train ekata
        train_idx_list.extend(group_sorted.index.tolist())
        continue

    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    idxs = group_sorted.index.tolist()
    train_idx_list.extend(idxs[:train_end])
    val_idx_list.extend(idxs[train_end:val_end])
    test_idx_list.extend(idxs[val_end:])

train_idx = np.array(train_idx_list)
val_idx = np.array(val_idx_list)
test_idx = np.array(test_idx_list)

X_train, y_train = X_scaled[train_idx], y_final[train_idx]
X_val, y_val = X_scaled[val_idx], y_final[val_idx]
X_test, y_test = X_scaled[test_idx], y_final[test_idx]

print(f"\nTrain: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
print(f"Train transects: {meta_df.loc[train_idx, 'transect_id'].nunique()}")
print(f"Val transects: {meta_df.loc[val_idx, 'transect_id'].nunique()}")
print(f"Test transects: {meta_df.loc[test_idx, 'transect_id'].nunique()}")


# ------------------------------------------------------------
# STEP 7: Save
# ------------------------------------------------------------
np.savez(
    f"{OUTPUT_DIR}/lstm_sequences_fixed.npz",
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test,
)
meta_df.to_csv(f"{OUTPUT_DIR}/sequence_metadata_fixed.csv", index=False)
joblib.dump(scaler_X, f"{OUTPUT_DIR}/scaler_X.pkl")

print(f"\nSaved to {OUTPUT_DIR}/:")
print("  - lstm_sequences_fixed.npz")
print("  - sequence_metadata_fixed.csv")
print("  - scaler_X.pkl")
print("  - transect_stats.csv  <- inverse-transform karanna methanin")