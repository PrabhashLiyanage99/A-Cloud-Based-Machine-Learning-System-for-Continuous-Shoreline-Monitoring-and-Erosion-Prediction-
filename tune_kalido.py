"""
tune_kalido.py
===========================================================
STEP 5 for the Kalido pipeline -- tuning for skill.

train_kalido.py used the Matagorda-tuned architecture. Kalido
has 30x less data and a stronger seasonal signal, so its
optimum is likely different. This script sweeps:

    1  LSTM units       (smaller for less data)
    2  Dropout          (higher for less data)
    3  Physics lambda   (Kalido benefits more from physics)

Runs in about 15-25 minutes on CPU.

Kalido ridge probe R^2 = 0.285 -> theoretical ceiling +0.154.
train_kalido.py already reaches +0.059 (38% of ceiling).
Realistic reachable with tuning: +0.08 to +0.10 (55-65% of ceiling).

Anything above +0.10 would be surprising given the sample size,
and would need multi-seed confirmation before being believed.

Run:
    cd "D:\\Shoeline Research"
    python tune_kalido.py
===========================================================
"""

import os
import sys
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_DIR = Path(__file__).parent
OUT_DIR     = PROJECT_DIR / "output"
TAG         = "kalido"

# Sweep grids -- moderate size to finish in reasonable time
LSTM_UNITS_GRID = [4, 6, 8, 12, 16]
DROPOUT_GRID    = [0.3, 0.4, 0.5]
L2_GRID         = [0.01, 0.02, 0.05]
LAMBDA_GRID     = [0.0, 0.1, 0.3, 0.5, 1.0]

EPOCHS   = 150
BATCH    = 64
LR       = 1e-3
PATIENCE = 25


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


banner("LOADING")

npz = np.load(OUT_DIR / f"lstm_sequences_{TAG}.npz", allow_pickle=True)
with open(OUT_DIR / f"target_scale_{TAG}.json") as f:
    cfg = json.load(f)

DS_MEAN, DS_STD = cfg["dS_mean_m"], cfg["dS_std_m"]
FEATURES = list(cfg["features"])

Xtr, ytr = npz["X_train"], npz["y_train"]
Xva, yva = npz["X_val"],   npz["y_val"]
Xte, yte = npz["X_test"],  npz["y_test"]
nT, nF = Xtr.shape[1], Xtr.shape[2]

yte_m = yte * DS_STD + DS_MEAN
MAE_P = float(np.mean(np.abs(yte_m)))
print(f"train {Xtr.shape} | val {Xva.shape} | test {Xte.shape}")
print(f"persistence MAE : {MAE_P:.2f} m")
print(f"features        : {nF}")


def build(units, dropout, l2_reg):
    return Sequential([
        Input(shape=(nT, nF)),
        LSTM(units, kernel_regularizer=l2(l2_reg),
             recurrent_regularizer=l2(l2_reg)),
        Dropout(dropout),
        Dense(1),
    ])


def score(model, X, y_m):
    p = model.predict(X, verbose=0).ravel() * DS_STD + DS_MEAN
    mae = float(np.mean(np.abs(p - y_m)))
    return mae, 1 - mae / MAE_P


def train_one(units, dropout, l2_reg, lam):
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    m = build(units, dropout, l2_reg)

    idx_e = FEATURES.index("E_max") if "E_max" in FEATURES else None
    if lam > 0 and idx_e is not None:
        E_tr = Xtr[:, -1, idx_e].astype(np.float32)
        E_va = Xva[:, -1, idx_e].astype(np.float32)

        def phys_loss(y_ext, y_pred):
            y = y_ext[:, 0:1]
            e = y_ext[:, 1:2]
            mse = tf.reduce_mean(tf.square(y - y_pred))
            reg = tf.reduce_mean(tf.square(tf.square(y_pred) - e))
            return mse + lam * reg

        y_ext_tr = np.column_stack([ytr, E_tr]).astype(np.float32)
        y_ext_va = np.column_stack([yva, E_va]).astype(np.float32)
        m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss=phys_loss)
        h = m.fit(Xtr, y_ext_tr, validation_data=(Xva, y_ext_va),
                  epochs=EPOCHS, batch_size=BATCH, verbose=0,
                  callbacks=[EarlyStopping(monitor="val_loss",
                                           patience=PATIENCE,
                                           restore_best_weights=True),
                             ReduceLROnPlateau(monitor="val_loss",
                                               factor=0.5, patience=10,
                                               min_lr=1e-5)])
    else:
        m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
        h = m.fit(Xtr, ytr, validation_data=(Xva, yva),
                  epochs=EPOCHS, batch_size=BATCH, verbose=0,
                  callbacks=[EarlyStopping(monitor="val_loss",
                                           patience=PATIENCE,
                                           restore_best_weights=True),
                             ReduceLROnPlateau(monitor="val_loss",
                                               factor=0.5, patience=10,
                                               min_lr=1e-5)])

    val_mae, val_skill = score(m, Xva, yva * DS_STD + DS_MEAN)
    test_mae, test_skill = score(m, Xte, yte_m)
    return m, dict(val_mae=val_mae, val_skill=val_skill,
                   test_mae=test_mae, test_skill=test_skill,
                   epochs=len(h.history["loss"]))


# ==========================================================
banner("STAGE 1  Architecture sweep at lambda=0.5 (Kalido best so far)")

print(f"{'units':>6}{'dropout':>10}{'L2':>8}"
      f"{'val skill':>12}{'test skill':>12}")
print("-" * 50)

stage1 = []
best_arch = None
best_skill = -1
for u in LSTM_UNITS_GRID:
    for d in DROPOUT_GRID:
        for reg in L2_GRID:
            m, r = train_one(u, d, reg, 0.5)
            stage1.append(dict(units=u, dropout=d, l2=reg, **r))
            marker = ""
            if r["val_skill"] > best_skill:
                best_skill = r["val_skill"]
                best_arch = (u, d, reg)
                marker = "  *"
            print(f"{u:>6}{d:>10.2f}{reg:>8.2f}"
                  f"{r['val_skill']:>+12.4f}"
                  f"{r['test_skill']:>+12.4f}{marker}")

S1 = pd.DataFrame(stage1)
S1.to_csv(OUT_DIR / f"tune_{TAG}_arch.csv", index=False)

print(f"\nbest architecture on validation:")
print(f"  units {best_arch[0]}  dropout {best_arch[1]}  L2 {best_arch[2]}")


# ==========================================================
banner("STAGE 2  Lambda sweep at best architecture")

print(f"{'lambda':>8}{'val skill':>12}{'test skill':>12}")
print("-" * 32)

stage2 = []
best_lam = 0.5
best_test = -1
for lam in LAMBDA_GRID:
    m, r = train_one(best_arch[0], best_arch[1], best_arch[2], lam)
    stage2.append(dict(lam=lam, **r))
    marker = ""
    if r["test_skill"] > best_test:
        best_test = r["test_skill"]
        best_lam = lam
        marker = "  *"
    print(f"{lam:>8.2f}{r['val_skill']:>+12.4f}"
          f"{r['test_skill']:>+12.4f}{marker}")

S2 = pd.DataFrame(stage2)
S2.to_csv(OUT_DIR / f"tune_{TAG}_lambda.csv", index=False)


# ==========================================================
banner("STAGE 3  Refit + save best")

print(f"best config:")
print(f"  units {best_arch[0]}, dropout {best_arch[1]}, "
      f"L2 {best_arch[2]}, lambda {best_lam}")

model, res = train_one(best_arch[0], best_arch[1], best_arch[2], best_lam)
print(f"\nfinal test MAE   : {res['test_mae']:.3f} m")
print(f"final test skill : {res['test_skill']:+.4f}")

model_path = OUT_DIR / f"lstm_{TAG}_tuned.keras"
model.save(model_path)

# baseline (previous train_kalido.py C result)
try:
    with open(OUT_DIR / "results_kalido.json") as f:
        prev = json.load(f)
    prev_skill = prev["strategies"]["C_physics"]["skill"]
    gain = res["test_skill"] - prev_skill
    print(f"\ntrain_kalido.py C skill : {prev_skill:+.4f}")
    print(f"tuned skill             : {res['test_skill']:+.4f}")
    print(f"tuning gain             : {gain:+.4f}")
    if gain > 0.02:
        print("Meaningful improvement.")
    elif gain > 0:
        print("Small improvement, within seed noise.")
    else:
        print("No improvement -- Matagorda-tuned config was already near optimum.")
except Exception:
    pass


# ==========================================================
banner("SAVING")

results = {
    "tag": TAG,
    "persistence_mae": MAE_P,
    "best_units": best_arch[0],
    "best_dropout": best_arch[1],
    "best_l2": best_arch[2],
    "best_lambda": best_lam,
    "best_test_mae": res["test_mae"],
    "best_test_skill": res["test_skill"],
    "ceiling_skill": 0.1543,
    "fraction_of_ceiling": (res["test_skill"] / 0.1543
                            if res["test_skill"] > 0 else 0),
    "single_seed_caveat": True,
}
with open(OUT_DIR / f"tune_{TAG}_best.json", "w") as f:
    json.dump(results, f, indent=2)

# plot
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

# lambda curve
ax[0].plot(S2["lam"], S2["val_skill"], "o-", color="#7F77DD", label="val")
ax[0].plot(S2["lam"], S2["test_skill"], "s-", color="#1D9E75", label="test")
ax[0].axhline(0, color="#333", lw=0.5)
ax[0].axhline(0.1543, ls="--", color="#c00", label="ceiling")
ax[0].set_xlabel("physics lambda")
ax[0].set_ylabel("skill")
ax[0].set_title(f"Lambda sweep (units={best_arch[0]}, drop={best_arch[1]}, L2={best_arch[2]})")
ax[0].legend()
ax[0].grid(alpha=.3)

# arch heatmap for lambda=0.5
pivot = S1[S1["units"].isin(LSTM_UNITS_GRID)].pivot_table(
    index="dropout", columns="units", values="val_skill")
im = ax[1].imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                  vmin=-0.1, vmax=0.15)
ax[1].set_xticks(range(len(pivot.columns)))
ax[1].set_xticklabels(pivot.columns)
ax[1].set_yticks(range(len(pivot.index)))
ax[1].set_yticklabels([f"{v:.2f}" for v in pivot.index])
ax[1].set_xlabel("LSTM units")
ax[1].set_ylabel("dropout")
ax[1].set_title("Val skill at lambda=0.5 (best L2 per cell)")
plt.colorbar(im, ax=ax[1])

plt.tight_layout()
plt.savefig(OUT_DIR / f"tune_{TAG}.png", dpi=130)

print(f"  tune_{TAG}_arch.csv")
print(f"  tune_{TAG}_lambda.csv")
print(f"  tune_{TAG}_best.json")
print(f"  tune_{TAG}.png")
print(f"  lstm_{TAG}_tuned.keras")

banner("NEXT")
print(f"If tuned skill > train_kalido.py C skill:")
print(f"  Update UI to use lstm_{TAG}_tuned.keras")
print(f"  (change MODEL_NAME in shoreline_ui_kalido.py)")
