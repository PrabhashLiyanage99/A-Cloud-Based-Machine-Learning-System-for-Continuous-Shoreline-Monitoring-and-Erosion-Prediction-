"""
train_lstm_v6_6mo.py
===========================================================
Adapted from train_lstm_v4.py - trains on lstm_sequences_v6_6mo.npz
(6-month lookback window version) and reports the SKILL SCORE
against a naive persistence baseline (dS = 0, "the beach didn't move").

    skill = 1 - (MAE_model / MAE_persistence)

    skill >  0   model is genuinely predicting
    skill == 0   model is no better than "the beach didn't move"
    skill <  0   model is worse than doing nothing

Run:
    cd /d "D:\\Shoeline Research"
    python train_lstm_v6_6mo.py
===========================================================
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(PROJECT_DIR, "output")

# ⭐ v6_6mo file names
SEQ_FILE   = "lstm_sequences_v7_3mo.npz"
SCALE_FILE = "target_scale_v7_3mo.json"
MODEL_OUT  = "lstm_model_v7_3mo.keras"
RESULTS_JSON = "results_v7_3mo.json"
RESULTS_PNG  = "results_v7_3mo.png"

EPOCHS = 100
BATCH  = 256
LR     = 1e-3


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ----------------------------------------------------------
banner("LOADING - v6_6mo (6-month lookback)")

d = np.load(os.path.join(OUT_DIR, SEQ_FILE), allow_pickle=True)
with open(os.path.join(OUT_DIR, SCALE_FILE)) as f:
    cfg = json.load(f)

X_train, y_train = d["X_train"], d["y_train"]
X_val,   y_val   = d["X_val"],   d["y_val"]
X_test,  y_test  = d["X_test"],  d["y_test"]

DS_MEAN = cfg["dS_mean_m"]
DS_STD  = cfg["dS_std_m"]

print("features :", list(cfg["features"]))
print(f"train {X_train.shape} | val {X_val.shape} | test {X_test.shape}")
print(f"dS scaling: mean {DS_MEAN:.3f} m, std {DS_STD:.3f} m")
if cfg.get("measurement_noise_m"):
    print(f"measurement noise: {cfg['measurement_noise_m']:.2f} m")


# ----------------------------------------------------------
banner("BASELINES  (metres, test set)")

y_test_m = y_test * DS_STD + DS_MEAN

mae_persist  = float(np.mean(np.abs(y_test_m)))
rmse_persist = float(np.sqrt(np.mean(y_test_m ** 2)))
mae_mean     = float(np.mean(np.abs(y_test_m - DS_MEAN)))

print(f"persistence (dS=0) MAE {mae_persist:7.2f} m  RMSE {rmse_persist:7.2f} m")
print(f"train mean         MAE {mae_mean:7.2f} m")


# ----------------------------------------------------------
banner("MODEL")

n_steps, n_feat = X_train.shape[1], X_train.shape[2]

model = Sequential([
    LSTM(16, input_shape=(n_steps, n_feat),
         kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01)),
    Dropout(0.2),
    Dense(8, activation="relu", kernel_regularizer=l2(0.01)),
    Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(LR),
              loss="mse", metrics=["mae"])
model.summary()

cbs = [
    EarlyStopping(monitor="val_loss", patience=15,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                      patience=7, min_lr=1e-5, verbose=1),
]

hist = model.fit(X_train, y_train,
                 validation_data=(X_val, y_val),
                 epochs=EPOCHS, batch_size=BATCH,
                 callbacks=cbs, verbose=2)


# ----------------------------------------------------------
banner("RESULTS")

pred_z = model.predict(X_test, verbose=0).ravel()
pred_m = pred_z * DS_STD + DS_MEAN

mae_lstm  = float(np.mean(np.abs(pred_m - y_test_m)))
rmse_lstm = float(np.sqrt(np.mean((pred_m - y_test_m) ** 2)))
bias      = float(np.mean(pred_m - y_test_m))

ss_res = np.sum((y_test_m - pred_m) ** 2)
ss_tot = np.sum((y_test_m - y_test_m.mean()) ** 2)
r2 = float(1 - ss_res / ss_tot)

skill_mae  = 1 - mae_lstm / mae_persist
skill_rmse = 1 - rmse_lstm / rmse_persist

tl = hist.history["loss"][-1]
vl = hist.history["val_loss"][-1]

print(f"epochs run     : {len(hist.history['loss'])}")
print(f"train / val    : {tl:.4f} / {vl:.4f}   (ratio {vl/tl:.2f}x)")
print()
print(f"{'model':<22}{'MAE (m)':>10}{'RMSE (m)':>11}")
print("-" * 43)
print(f"{'persistence':<22}{mae_persist:>10.2f}{rmse_persist:>11.2f}")
print(f"{'LSTM v6_6mo':<22}{mae_lstm:>10.2f}{rmse_lstm:>11.2f}")
print()
print(f"bias           : {bias:+.2f} m")
print(f"R2             : {r2:.4f}")
print(f"SKILL vs persistence (MAE)  : {skill_mae:+.4f}")
print(f"SKILL vs persistence (RMSE) : {skill_rmse:+.4f}")

print()
if skill_mae > 0.05:
    print(">>> The model is genuinely predicting. Move on to the")
    print(">>> physics-informed version and compare against this.")
elif skill_mae > 0:
    print(">>> Marginal skill. Real but weak. Worth reporting honestly,")
    print(">>> and a good baseline for the physics version to beat.")
else:
    print(">>> NO SKILL. The model is not beating 'the beach did not move'.")
    print(">>> Do not proceed to PI-LSTM yet. Likely causes:")
    print(">>>   - monthly wave averages hide the storms that move sand")
    print(">>>   - one ERA5 point for 19 km of coast")
    print(">>>   - measurement noise vs real signal ratio too low")


# ----------------------------------------------------------
banner("SAVING")

model.save(os.path.join(OUT_DIR, MODEL_OUT))

with open(os.path.join(OUT_DIR, RESULTS_JSON), "w") as f:
    json.dump({
        "version": "v6_6mo",
        "mae_m": mae_lstm, "rmse_m": rmse_lstm,
        "bias_m": bias, "r2": r2,
        "baseline_persistence_mae_m": mae_persist,
        "baseline_persistence_rmse_m": rmse_persist,
        "skill_mae": skill_mae, "skill_rmse": skill_rmse,
        "train_loss": tl, "val_loss": vl,
        "epochs": len(hist.history["loss"]),
    }, f, indent=2)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

ax[0].plot(hist.history["loss"], label="train")
ax[0].plot(hist.history["val_loss"], label="val")
ax[0].set_title("loss")
ax[0].set_xlabel("epoch")
ax[0].legend()
ax[0].grid(alpha=.3)

lim = np.percentile(np.abs(y_test_m), 99)
ax[1].scatter(y_test_m, pred_m, s=3, alpha=.2)
ax[1].plot([-lim, lim], [-lim, lim], "r--", lw=1)
ax[1].set_xlim(-lim, lim)
ax[1].set_ylim(-lim, lim)
ax[1].set_xlabel("actual dS (m)")
ax[1].set_ylabel("predicted dS (m)")
ax[1].set_title(f"R2 = {r2:.3f}")
ax[1].grid(alpha=.3)

ax[2].bar(["persistence", "LSTM v6_6mo"], [mae_persist, mae_lstm],
          color=["#999999", "#2E7D6F"])
ax[2].set_ylabel("MAE (m)")
ax[2].set_title(f"skill = {skill_mae:+.3f}")
ax[2].grid(alpha=.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, RESULTS_PNG), dpi=130)

print(f"  {MODEL_OUT}")
print(f"  {RESULTS_JSON}")
print(f"  {RESULTS_PNG}")
banner("DONE")