# ============================================================
# STEP B: Sequence Builder + Physics Info
# Fixed script ekatama, physics loss ekata ona wena additional
# columns add karanawa: S_prev, E_current, dt_years, a, b
# ============================================================

import pandas as pd
import numpy as np
import os
import joblib

LOOKBACK_WINDOW = 4
FEATURE_COLS = ["Hs", "Tp", "Dir", "wind_speed", "wind_dir"]
ERA5_FILE = "./Data/ALL_transects_era5_combined_FINAL.csv"
SHORELINE_DIR = "./Data/usa_TX_0015_timeseries"
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Data + calibration load karanna
# ------------------------------------------------------------
era5_df = pd.read_csv(ERA5_FILE)
era5_df["dates"] = pd.to_datetime(era5_df["dates"])

calib_df = pd.read_csv(f"{OUTPUT_DIR}/dean_equilibrium_calibration.csv")
calib_map = calib_df.set_index("transect_id")[["a", "b"]].to_dict("index")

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

# Per-transect normalization (fixed script ekema)
transect_stats = shoreline_df.groupby("transect_id")["chainage"].agg(
    ["mean", "std"]
).rename(columns={"mean": "transect_mean", "std": "transect_std"})
transect_stats["transect_std"] = transect_stats["transect_std"].replace(0, np.nan)
transect_stats["transect_std"] = transect_stats["transect_std"].fillna(
    transect_stats["transect_std"].mean()
)
shoreline_df = shoreline_df.merge(transect_stats, on="transect_id", how="left")
shoreline_df["chainage_normalized"] = (
    (shoreline_df["chainage"] - shoreline_df["transect_mean"]) / shoreline_df["transect_std"]
)

# ------------------------------------------------------------
# Sequence builder - dan physics fields ekathu karagena
# ------------------------------------------------------------
def build_sequences_physics(era5_df, shoreline_df, feature_cols, window=LOOKBACK_WINDOW):
    X_list, y_list, meta_list = [], [], []

    for transect_id, group in shoreline_df.groupby("transect_id"):
        if transect_id not in calib_map:
            continue  # calibration nathi transects skip

        era5_t = era5_df[era5_df["transect_id"] == transect_id].sort_values("dates").reset_index(drop=True)
        if era5_t.empty:
            continue

        group = group.sort_values("dates").reset_index(drop=True)
        a, b = calib_map[transect_id]["a"], calib_map[transect_id]["b"]

        for i in range(1, len(group)):  # Start from 1 to always have previous observation
            row = group.iloc[i]
            prev_row = group.iloc[i - 1]
            
            obs_date = row["dates"]
            target = row["chainage_normalized"]
            S_prev = prev_row["chainage"]
            dt_years = (obs_date - prev_row["dates"]).days / 365.25
            
            if dt_years <= 0:
                continue

            # Find available months for this observation
            available_pos = np.where(era5_t["dates"] <= obs_date)[0]
            if len(available_pos) < window:
                continue

            end_pos = available_pos[-1]
            window_pos = available_pos[-window:]
            seq = era5_t.iloc[window_pos][feature_cols].values

            E_current = era5_t.iloc[end_pos]["Hs"] ** 2

            if np.isnan(seq).any() or np.isnan(target) or np.isnan(E_current):
                continue

            X_list.append(seq)
            y_list.append(target)
            meta_list.append({
                "transect_id": transect_id,
                "obs_date": obs_date,
                "S_prev": S_prev,
                "E_current": E_current,
                "dt_years": dt_years,
                "a": a, "b": b,
                "transect_mean": row["transect_mean"],
                "transect_std": row["transect_std"],
                "raw_chainage": row["chainage"],
            })

    X = np.array(X_list)
    y = np.array(y_list)
    meta_df = pd.DataFrame(meta_list)
    return X, y, meta_df


X, y, meta_df = build_sequences_physics(era5_df, shoreline_df, FEATURE_COLS, LOOKBACK_WINDOW)
print(f"Built {X.shape[0]} sequences with physics info")

# ------------------------------------------------------------
# Feature scaling
# ------------------------------------------------------------
from sklearn.preprocessing import StandardScaler

n_samples, window, n_features = X.shape
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X.reshape(-1, n_features)).reshape(n_samples, window, n_features)

# ------------------------------------------------------------
# ⭐ y_extended - physics loss ekata ona siyalu columns ekama tensor ekaka
# columns: [target_norm, S_prev, E_current, dt_years, a, b, transect_mean, transect_std]
# ------------------------------------------------------------
y_extended = np.column_stack([
    y,
    meta_df["S_prev"].values,
    meta_df["E_current"].values,
    meta_df["dt_years"].values,
    meta_df["a"].values,
    meta_df["b"].values,
    meta_df["transect_mean"].values,
    meta_df["transect_std"].values,
])

# ------------------------------------------------------------
# Stratified split (fixed script ekema logic eka)
# ------------------------------------------------------------
meta_df = meta_df.reset_index(drop=True)
train_idx_list, val_idx_list, test_idx_list = [], [], []

for transect_id, group in meta_df.groupby("transect_id"):
    group_sorted = group.sort_values("obs_date")
    n = len(group_sorted)
    if n < 5:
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

X_train, y_train = X_scaled[train_idx], y_extended[train_idx]
X_val, y_val = X_scaled[val_idx], y_extended[val_idx]
X_test, y_test = X_scaled[test_idx], y_extended[test_idx]

np.savez(
    f"{OUTPUT_DIR}/lstm_sequences_physics.npz",
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test,
)
joblib.dump(scaler_X, f"{OUTPUT_DIR}/scaler_X_physics.pkl")
meta_df.to_csv(f"{OUTPUT_DIR}/sequence_metadata_physics.csv", index=False)

print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
print(f"Saved: {OUTPUT_DIR}/lstm_sequences_physics.npz")