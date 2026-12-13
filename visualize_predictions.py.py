# ============================================================
# Visualization Script: Predictions vs Actual + Loss Curves
# ============================================================

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')  # display nathi environment ekaka save karanna
import matplotlib.pyplot as plt

OUTPUT_DIR = "./output"

# ------------------------------------------------------------
# STEP 1: Model + data + stats load karanna
# ------------------------------------------------------------
model = tf.keras.models.load_model(f"{OUTPUT_DIR}/lstm_model_fixed.keras")
data = np.load(f"{OUTPUT_DIR}/lstm_sequences_fixed.npz")
X_test, y_test = data["X_test"], data["y_test"]

transect_stats = pd.read_csv(f"{OUTPUT_DIR}/transect_stats.csv")
meta_df = pd.read_csv(f"{OUTPUT_DIR}/sequence_metadata_fixed.csv")

# ------------------------------------------------------------
# STEP 2: Predictions ganna
# ------------------------------------------------------------
y_pred_normalized = model.predict(X_test).flatten()

# ------------------------------------------------------------
# STEP 3: Normalized values actual meters walata convert karanna
# (per-sample transect_std/mean eken - accurate widiyata)
# ------------------------------------------------------------
# test set eke thiyena meta rows adui - test_idx eken match karanna ona
# meme sarala widiyata: last N rows (meta_df eke test kotasa)
n_test = len(y_test)
test_meta = meta_df.tail(n_test).reset_index(drop=True)

y_test_meters = y_test * test_meta["transect_std"].values + test_meta["transect_mean"].values
y_pred_meters = y_pred_normalized * test_meta["transect_std"].values + test_meta["transect_mean"].values

mae_meters = np.mean(np.abs(y_test_meters - y_pred_meters))
print(f"Accurate Test MAE (meters): {mae_meters:.2f} m")

# ------------------------------------------------------------
# STEP 4: Visualization 1 - Predicted vs Actual scatter plot
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test_meters, y_pred_meters, alpha=0.4, s=15)
min_v = min(y_test_meters.min(), y_pred_meters.min())
max_v = max(y_test_meters.max(), y_pred_meters.max())
axes[0].plot([min_v, max_v], [min_v, max_v], 'r--', label='Perfect prediction')
axes[0].set_xlabel('Actual chainage (m)')
axes[0].set_ylabel('Predicted chainage (m)')
axes[0].set_title(f'Predicted vs Actual (MAE = {mae_meters:.2f} m)')
axes[0].legend()

# ------------------------------------------------------------
# STEP 5: Visualization 2 - Time series ekaka transect ekakata
# (first transect eke test data pennanawa)
# ------------------------------------------------------------
sample_transect = test_meta["transect_id"].iloc[0]
mask = test_meta["transect_id"] == sample_transect

dates_sample = pd.to_datetime(test_meta.loc[mask, "obs_date"])
actual_sample = y_test_meters[mask.values]
pred_sample = y_pred_meters[mask.values]

sort_order = np.argsort(dates_sample.values)

axes[1].plot(dates_sample.values[sort_order], actual_sample[sort_order],
             'o-', label='Actual', color='steelblue')
axes[1].plot(dates_sample.values[sort_order], pred_sample[sort_order],
             'x--', label='Predicted', color='orangered')
axes[1].set_title(f'Shoreline Position: {sample_transect}')
axes[1].set_xlabel('Date')
axes[1].set_ylabel('Chainage (m)')
axes[1].legend()
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/predictions_visualization.png", dpi=150)
print(f"Saved: {OUTPUT_DIR}/predictions_visualization.png")