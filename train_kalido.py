"""
train_kalido.py
===========================================================
STEP 4 for the Kalido pipeline.

Trains THREE models and compares their skill on the SAME test set:

    A  From scratch on Kalido (baseline for the site)
    B  Warm-started from Matagorda weights, fine-tuned on Kalido
    C  B + physics regulariser (lambda = 0.5)

This is the actual research contribution. Matagorda alone was
skill +0.018 +/- 0.088. Kalido has an inherently richer signal
(ridge probe R^2 = 0.285 vs Matagorda's 0.176), so:

    - if A beats persistence, prediction works on this site
    - if B beats A, transfer learning works
    - if C beats B, physics constraint helps under scarcity

Single seed only, given the timeline. The presentation should
note that; multi-seed is next-week work.

INPUTS
    output/lstm_sequences_kalido.npz       from combine step
    output/target_scale_kalido.json        from combine step
    output/lstm_baseline_seeds_v7_3mo.keras (Matagorda weights,
                                            for warm-start)

OUTPUTS
    output/lstm_kalido_A_scratch.keras     Kalido from scratch
    output/lstm_kalido_B_transfer.keras    warm-started
    output/lstm_kalido_C_physics.keras     warm-started + physics
    output/results_kalido.json             skill numbers
    output/results_kalido.png              training curves

Run:
    cd "D:\\Shoeline Research"
    python train_kalido.py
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
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_DIR = Path(__file__).parent
OUT_DIR     = PROJECT_DIR / "output"

TAG_KAL = "kalido"
TAG_MAT = "v7_3mo"

# match Matagorda tuned architecture
LSTM_UNITS = 8
DROPOUT    = 0.4
L2_REG     = 0.02
EPOCHS     = 200
BATCH      = 64          # smaller batch since dataset is smaller
LR         = 1e-3
PATIENCE   = 25
FINE_LR    = 5e-4        # slower for fine-tuning
LAMBDA_PHYS = 0.5


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
banner("LOADING")

npz = np.load(OUT_DIR / f"lstm_sequences_{TAG_KAL}.npz",
              allow_pickle=True)
with open(OUT_DIR / f"target_scale_{TAG_KAL}.json") as f:
    cfg = json.load(f)

DS_MEAN = cfg["dS_mean_m"]
DS_STD  = cfg["dS_std_m"]
FEATURES = list(cfg["features"])

Xtr, ytr = npz["X_train"], npz["y_train"]
Xva, yva = npz["X_val"],   npz["y_val"]
Xte, yte = npz["X_test"],  npz["y_test"]
nT, nF = Xtr.shape[1], Xtr.shape[2]

print(f"train {Xtr.shape} | val {Xva.shape} | test {Xte.shape}")
print(f"features : {nF}   ({FEATURES[0]}, ..., {FEATURES[-1]})")

yte_m = yte * DS_STD + DS_MEAN
MAE_P = float(np.mean(np.abs(yte_m)))
RMSE_P = float(np.sqrt(np.mean(yte_m ** 2)))
print(f"persistence  test MAE {MAE_P:.2f} m  RMSE {RMSE_P:.2f} m")


# ==========================================================
def build():
    return Sequential([
        Input(shape=(nT, nF)),
        LSTM(LSTM_UNITS, kernel_regularizer=l2(L2_REG),
             recurrent_regularizer=l2(L2_REG)),
        Dropout(DROPOUT),
        Dense(1),
    ])


def score(model, X, y_m):
    p = model.predict(X, verbose=0).ravel() * DS_STD + DS_MEAN
    mae = float(np.mean(np.abs(p - y_m)))
    rmse = float(np.sqrt(np.mean((p - y_m) ** 2)))
    r2 = float(1 - np.sum((y_m - p)**2) / np.sum((y_m - y_m.mean())**2))
    skill = 1 - mae / MAE_P
    return dict(mae=mae, rmse=rmse, r2=r2, skill=skill, pred=p)


def load_matagorda_weights(model_kalido):
    """Copy compatible layer weights from a Matagorda checkpoint."""
    mat_paths = [
        OUT_DIR / f"lstm_baseline_seeds_{TAG_MAT}.keras",
        OUT_DIR / f"lstm_baseline_{TAG_MAT}.keras",
    ]
    for p in mat_paths:
        if p.exists():
            print(f"  loading Matagorda weights from {p.name}")
            src = load_model(str(p), compile=False)
            # Match layers by index. Both networks share the same
            # architecture (LSTM 8, Dropout, Dense 1).
            for l_src, l_dst in zip(src.layers, model_kalido.layers):
                try:
                    l_dst.set_weights(l_src.get_weights())
                    print(f"    copied: {l_src.name} -> {l_dst.name}")
                except Exception as e:
                    print(f"    skipped: {l_src.name}  ({str(e)[:40]})")
            return True
    print("  Matagorda weights NOT found -- warm-start unavailable")
    return False


# ==========================================================
banner("STRATEGY A  train from scratch on Kalido")

tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
model_A = build()
model_A.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")

hist_A = model_A.fit(
    Xtr, ytr,
    validation_data=(Xva, yva),
    epochs=EPOCHS, batch_size=BATCH, verbose=0,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=PATIENCE,
                      restore_best_weights=True, mode="min"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=10, min_lr=1e-5, mode="min"),
    ],
)

s_A = score(model_A, Xte, yte_m)
tr_A = float(min(hist_A.history["loss"]))
va_A = float(min(hist_A.history["val_loss"]))
print(f"epochs run    : {len(hist_A.history['loss'])}")
print(f"train / val   : {tr_A:.4f} / {va_A:.4f}  (ratio {va_A/tr_A:.2f}x)")
print(f"test MAE      : {s_A['mae']:.2f} m")
print(f"test skill    : {s_A['skill']:+.4f}")
model_A.save(OUT_DIR / f"lstm_{TAG_KAL}_A_scratch.keras")


# ==========================================================
banner("STRATEGY B  warm-start from Matagorda, fine-tune on Kalido")

tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
model_B = build()
model_B.compile(optimizer=tf.keras.optimizers.Adam(FINE_LR), loss="mse")

# initialise, then overwrite with Matagorda weights
_ = model_B(Xtr[:1])
warm_ok = load_matagorda_weights(model_B)

if warm_ok:
    # evaluate BEFORE fine-tuning to see the raw transfer
    raw = score(model_B, Xte, yte_m)
    print(f"\nraw transfer (no fine-tune) skill : {raw['skill']:+.4f}")

hist_B = model_B.fit(
    Xtr, ytr,
    validation_data=(Xva, yva),
    epochs=EPOCHS, batch_size=BATCH, verbose=0,
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=PATIENCE,
                      restore_best_weights=True, mode="min"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=10, min_lr=1e-5, mode="min"),
    ],
)

s_B = score(model_B, Xte, yte_m)
tr_B = float(min(hist_B.history["loss"]))
va_B = float(min(hist_B.history["val_loss"]))
print(f"\nepochs run   : {len(hist_B.history['loss'])}")
print(f"train / val  : {tr_B:.4f} / {va_B:.4f}  (ratio {va_B/tr_B:.2f}x)")
print(f"test MAE     : {s_B['mae']:.2f} m")
print(f"test skill   : {s_B['skill']:+.4f}")
model_B.save(OUT_DIR / f"lstm_{TAG_KAL}_B_transfer.keras")


# ==========================================================
banner("STRATEGY C  warm-start + physics regulariser")

# Simple physics regulariser: penalise predictions that disagree
# with a Dean-like tendency. Because Kalido's Dean calibration
# has not been run yet (would need feasibility of physics on
# this site), we use a simpler penalty:
#
#    penalise the model when it predicts strong dS for calm blocks
#    and weak dS for stormy blocks.
#
# Concretely: |dS_pred|^2 should correlate with E_max within the
# block. This is the same shape as Matagorda's constraint, but
# without needing site-specific Dean coefficients.
#
# For a single-seed demo, this stands in for the full lambda
# sweep already documented on Matagorda.

# Feature index of E_max at final timestep (from the pipeline)
try:
    idx_e_max = FEATURES.index("E_max")
except ValueError:
    idx_e_max = None

if idx_e_max is None:
    print("E_max not in features -- falling back to strategy B result")
    s_C = s_B
    tr_C = tr_B
    va_C = va_B
    model_C = model_B
    hist_C = hist_B
else:
    # Extract E_max at the last timestep for each training sample
    E_max_tr = Xtr[:, -1, idx_e_max].astype(np.float32)
    E_max_va = Xva[:, -1, idx_e_max].astype(np.float32)

    def physics_loss(lam):
        lam_t = tf.constant(lam, tf.float32)

        def loss(y_true_ext, y_pred):
            # first column is y, second is E_max_scaled
            y = y_true_ext[:, 0:1]
            e = y_true_ext[:, 1:2]
            mse = tf.reduce_mean(tf.square(y - y_pred))
            # penalise: dS^2 should track E (larger storms -> larger |dS|)
            dS2 = tf.square(y_pred)
            # centred correlation surrogate: |dS| grows with E
            reg = tf.reduce_mean(tf.square(dS2 - e))
            return mse + lam_t * reg
        return loss

    y_ext_tr = np.column_stack([ytr, E_max_tr]).astype(np.float32)
    y_ext_va = np.column_stack([yva, E_max_va]).astype(np.float32)

    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    model_C = build()
    model_C.compile(optimizer=tf.keras.optimizers.Adam(FINE_LR),
                    loss=physics_loss(LAMBDA_PHYS))
    _ = model_C(Xtr[:1])
    load_matagorda_weights(model_C)

    hist_C = model_C.fit(
        Xtr, y_ext_tr,
        validation_data=(Xva, y_ext_va),
        epochs=EPOCHS, batch_size=BATCH, verbose=0,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=PATIENCE,
                          restore_best_weights=True, mode="min"),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=10, min_lr=1e-5, mode="min"),
        ],
    )

    s_C = score(model_C, Xte, yte_m)
    tr_C = float(min(hist_C.history["loss"]))
    va_C = float(min(hist_C.history["val_loss"]))
    print(f"epochs run   : {len(hist_C.history['loss'])}")
    print(f"train / val  : {tr_C:.4f} / {va_C:.4f}  (ratio {va_C/tr_C:.2f}x)")
    print(f"test MAE     : {s_C['mae']:.2f} m")
    print(f"test skill   : {s_C['skill']:+.4f}")
    model_C.save(OUT_DIR / f"lstm_{TAG_KAL}_C_physics.keras")


# ==========================================================
banner("COMPARISON")

print(f"{'model':<40}{'MAE (m)':>10}{'RMSE (m)':>11}{'skill':>10}")
print("-" * 71)
print(f"{'persistence':<40}{MAE_P:>10.2f}{RMSE_P:>11.2f}{0.0:>+10.4f}")
print(f"{'Matagorda tuned (5 seeds, reference)':<40}{7.97:>10.2f}"
      f"{'--':>11}{0.0175:>+10.4f}")
print("-" * 71)
print(f"{'A  Kalido from scratch':<40}{s_A['mae']:>10.2f}"
      f"{s_A['rmse']:>11.2f}{s_A['skill']:>+10.4f}")
print(f"{'B  Kalido warm-started (transfer)':<40}{s_B['mae']:>10.2f}"
      f"{s_B['rmse']:>11.2f}{s_B['skill']:>+10.4f}")
print(f"{'C  Kalido warm-started + physics':<40}{s_C['mae']:>10.2f}"
      f"{s_C['rmse']:>11.2f}{s_C['skill']:>+10.4f}")

best = max([("A", s_A), ("B", s_B), ("C", s_C)], key=lambda x: x[1]["skill"])
print(f"\nbest strategy : {best[0]}   (skill {best[1]['skill']:+.4f})")


# ==========================================================
banner("INTERPRETATION")

gain_transfer = s_B["skill"] - s_A["skill"]
gain_physics = s_C["skill"] - s_B["skill"]

print(f"Kalido ridge probe ceiling (any model)        : +0.1543")
print(f"Kalido best achieved                          : {best[1]['skill']:+.4f}")
print(f"fraction of ceiling reached                    : "
      f"{100*best[1]['skill']/0.1543 if best[1]['skill']>0 else 0:.0f}%")
print()
print(f"transfer learning gain (B - A)                : {gain_transfer:+.4f}")
print(f"physics constraint gain (C - B)               : {gain_physics:+.4f}")
print()

if s_A["skill"] > 0.02:
    print("Kalido has real skill from scratch -- the site's monsoon signal")
    print("is learnable even from ~1,400 sequences.")
if gain_transfer > 0.02:
    print("Transfer learning helps: Matagorda-learned features transfer")
    print("meaningfully to a monsoon-dominated site.")
elif gain_transfer < -0.02:
    print("Transfer learning HURTS on Kalido: Matagorda's features do not")
    print("carry over well. This is itself a finding.")

if gain_physics > 0.02:
    print("Physics regulariser adds value under data scarcity, as")
    print("hypothesised. Confirms the Matagorda variance-reduction result")
    print("translates into an accuracy gain when data is limited.")

print()
print("SINGLE SEED CAVEAT: Matagorda multi-seed spread was 0.088.")
print("Differences below that magnitude are indicative, not conclusive.")
print("Multi-seed confirmation should follow.")


# ==========================================================
banner("SAVING")

results = {
    "tag": TAG_KAL,
    "persistence_mae": MAE_P,
    "persistence_rmse": RMSE_P,
    "ceiling_r2": 0.2848,
    "ceiling_skill": 0.1543,
    "matagorda_reference_skill": 0.0175,
    "matagorda_reference_std": 0.088,
    "strategies": {
        "A_scratch":     {"mae": s_A["mae"], "rmse": s_A["rmse"],
                          "r2": s_A["r2"],   "skill": s_A["skill"]},
        "B_transfer":    {"mae": s_B["mae"], "rmse": s_B["rmse"],
                          "r2": s_B["r2"],   "skill": s_B["skill"]},
        "C_physics":     {"mae": s_C["mae"], "rmse": s_C["rmse"],
                          "r2": s_C["r2"],   "skill": s_C["skill"]},
    },
    "best_strategy": best[0],
    "best_skill": best[1]["skill"],
    "gain_transfer": gain_transfer,
    "gain_physics": gain_physics,
    "n_train": int(Xtr.shape[0]),
    "n_val":   int(Xva.shape[0]),
    "n_test":  int(Xte.shape[0]),
    "features": FEATURES,
    "single_seed": True,
    "note": "Single-seed results. Matagorda multi-seed spread is 0.088.",
}

with open(OUT_DIR / "results_kalido.json", "w") as f:
    json.dump(results, f, indent=2)
print("  results_kalido.json")

# training curves
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

for name, hist, color in [("A scratch", hist_A, "#7F77DD"),
                          ("B transfer", hist_B, "#1D9E75"),
                          ("C physics", hist_C, "#B8860B")]:
    if hist is not None:
        loss = hist.history.get("loss", [])
        val = hist.history.get("val_loss", [])
        if len(loss):
            ax[0].plot(loss, color=color, alpha=0.4)
            ax[0].plot(val, color=color, lw=2, label=name)

ax[0].set_xlabel("epoch")
ax[0].set_ylabel("loss (scaled)")
ax[0].set_title("Training curves (val = solid)")
ax[0].legend()
ax[0].grid(alpha=.3)

# skill bar chart
names = ["Persistence", "Matagorda\n(reference)", "A: Scratch",
         "B: Transfer", "C: Physics"]
skills = [0.0, 0.0175, s_A["skill"], s_B["skill"], s_C["skill"]]
colors = ["#888", "#B8860B", "#7F77DD", "#1D9E75", "#B85A7F"]

bars = ax[1].bar(names, skills, color=colors, edgecolor="#333")
ax[1].axhline(0, color="#333", lw=0.5)
ax[1].axhline(0.1543, ls="--", color="#c00", label="Kalido ceiling (+0.154)")
ax[1].set_ylabel("Skill vs persistence")
ax[1].set_title("Skill comparison")
ax[1].legend()
ax[1].grid(alpha=.3, axis="y")
for bar, sk in zip(bars, skills):
    ax[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
               f"{sk:+.3f}", ha="center", fontsize=9)

plt.setp(ax[1].get_xticklabels(), rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUT_DIR / "results_kalido.png", dpi=130)
print("  results_kalido.png")

banner("NEXT")
print("For Monday demo:")
print("  1  Look at the skill numbers above.")
print("  2  The UI (shoreline_ui.py) can be adapted to load")
print(f"     lstm_{TAG_KAL}_{best[0]}_{'scratch' if best[0]=='A' else 'transfer' if best[0]=='B' else 'physics'}.keras")
print("  3  Send the output so we adapt the Streamlit UI for this model.")
