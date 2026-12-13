# ============================================================
# STEP A: Dean Equilibrium Calibration
# Eeq(S) = a*S + b  -  transect ekakata wenama calibrate karanawa
# Meka: transect eke historical (S, E) pairs walin linear regression
# ============================================================

import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LinearRegression

ERA5_FILE = "./Data/ALL_transects_era5_combined_FINAL.csv"
SHORELINE_DIR = "./Data/usa_TX_0015_timeseries"
OUTPUT_DIR = "./output"

# ------------------------------------------------------------
# Data load karanna (fixed script ekema logic eka)
# ------------------------------------------------------------
era5_df = pd.read_csv(ERA5_FILE)
era5_df["dates"] = pd.to_datetime(era5_df["dates"])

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

# ------------------------------------------------------------
# Sama transect ekata, sama masayakata thiyena S (chainage) saha
# E (wave energy proxy = Hs^2) merge karanawa
# ------------------------------------------------------------
records = []
for transect_id, group in shoreline_df.groupby("transect_id"):
    era5_t = era5_df[era5_df["transect_id"] == transect_id].sort_values("dates")
    if era5_t.empty:
        continue

    era5_t = era5_t.set_index("dates")

    for _, row in group.iterrows():
        obs_date = row["dates"]
        nearest_months = era5_t.index[era5_t.index <= obs_date]
        if len(nearest_months) == 0:
            continue
        nearest_month = nearest_months[-1]
        hs = era5_t.loc[nearest_month, "Hs"]
        if pd.isna(hs):
            continue

        records.append({
            "transect_id": transect_id,
            "S": row["chainage"],
            "E": hs ** 2,   # wave energy proxy
        })

se_df = pd.DataFrame(records)
print(f"S-E pairs collected: {len(se_df)}")

# ------------------------------------------------------------
# Transect ekakata Eeq(S) = a*S + b calibrate karanawa
# (minimum 10 observations ona - nathnam reliable na)
# ------------------------------------------------------------
calibration_results = []

for transect_id, group in se_df.groupby("transect_id"):
    if len(group) < 10:
        continue
    reg = LinearRegression().fit(group[["S"]], group["E"])
    calibration_results.append({
        "transect_id": transect_id,
        "a": reg.coef_[0],
        "b": reg.intercept_,
        "n_observations": len(group),
        "r_squared": reg.score(group[["S"]], group["E"]),
    })

calib_df = pd.DataFrame(calibration_results)
calib_df.to_csv(f"{OUTPUT_DIR}/dean_equilibrium_calibration.csv", index=False)

print(f"\nCalibrated {len(calib_df)} transects")
print(calib_df.head())
print(f"\nAverage R-squared: {calib_df['r_squared'].mean():.3f}")
print("(R-squared adui nam - me transect ekata Dean equilibrium")
print(" assumption eka ehema hoda match ekak wenne nathi wenna puluwan)")
print(f"\nSaved: {OUTPUT_DIR}/dean_equilibrium_calibration.csv")