"""
multi_seed_kalido.py
===========================================================
POST-MONDAY, Day 1 priority task.

Runs the tune_kalido.py BEST CONFIG (units=4, dropout=0.4,
L2=0.01, lambda=0.3 -- physics-regularised, trained from
scratch, NO Matagorda warm-start, matching exactly what
tune_kalido.py's train_one() does) across N different seeds
and reports mean +/- std skill.

WHY this matters (from PROJECT_CONTEXT v3):
    "Don't lambda-sweep single seed (0.088 variance swamps
    effects)" -- the same caution applies to reporting a
    single-seed skill number as if it were stable. Matagorda's
    5-seed spread was +-0.088; Kalido's single-seed +0.089
    result needs the same confirmation before it's presented
    as a stable number rather than a lucky seed.

This script does NOT re-tune architecture. It re-uses the
exact best config already found by tune_kalido.py and only
varies the random seed (numpy + tensorflow), which affects:
    - weight initialisation
    - the EarlyStopping trajectory (data order shouldn't
      change since batches are still deterministic per seed,
      but init dominates for a network this small)

INPUTS
    output/lstm_sequences_kalido.npz     from combine step
    output/target_scale_kalido.json      from combine step
    output/tune_kalido_best.json         to confirm config matches

OUTPUTS
    output/multi_seed_kalido_results.json   per-seed + mean/std
    output/multi_seed_kalido.png            skill per seed + error bar

Run:
    cd "D:\\Shoeline Research"
    .venv\\Scripts\\activate
    python multi_seed_kalido.py
===========================================================
"""

import os
import sys
import json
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

PROJECT_DIR = Path(__file__).parent
OUT_DIR     = PROJECT_DIR / "output"
TAG         = "kalido"

# ── BEST CONFIG from tune_kalido.py (do not re-tune here) ────
BEST_UNITS   = 4
BEST_DROPOUT = 0.4
BEST_L2      = 0.01
BEST_LAMBDA  = 0.3

# ── Seeds to run ───────────────────────────────────────────
SEEDS = [42, 7, 123, 2024, 99]   # 5 seeds, matches Matagorda's seed count

EPOCHS   = 150
BATCH    = 64
LR       = 1e-3
PATIENCE = 25

CEILING_SKILL = 0.1543   # Kalido ridge probe ceiling, from feasibility check


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
banner("LOADING")

npz_path = OUT_DIR / f"lstm_sequences_{TAG}.npz"
cfg_path = OUT_DIR / f"target_scale_{TAG}.json"
best_path = OUT_DIR / f"tune_{TAG}_best.json"

for p, name in [(npz_path, "sequences"), (cfg_path, "target scale")]:
    if not p.exists():
        print(f"  [ERROR] {name} not found: {p}")
        sys.exit(1)

npz = np.load(npz_path, allow_pickle=True)
with open(cfg_path) as f:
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

# Sanity-check config against tune_kalido_best.json if present
if best_path.exists():
    with open(best_path) as f:
        prev_best = json.load(f)
    mismatch = (
        prev_best.get("best_units")   != BEST_UNITS or
        prev_best.get("best_dropout") != BEST_DROPOUT or
        prev_best.get("best_l2")      != BEST_L2 or
        prev_best.get("best_lambda")  != BEST_LAMBDA
    )
    if mismatch:
        print("\n  [WARN] Config here does not match tune_kalido_best.json:")
        print(f"    here : units={BEST_UNITS} dropout={BEST_DROPOUT} "
              f"L2={BEST_L2} lambda={BEST_LAMBDA}")
        print(f"    saved: units={prev_best.get('best_units')} "
              f"dropout={prev_best.get('best_dropout')} "
              f"L2={prev_best.get('best_l2')} lambda={prev_best.get('best_lambda')}")
        print("    Update BEST_* constants above to match, then re-run.")
    else:
        print("\n  Config matches tune_kalido_best.json. Good.")
else:
    print("\n  [WARN] tune_kalido_best.json not found -- proceeding with "
          "hardcoded config, but you should verify it matches your tuned run.")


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
    rmse = float(np.sqrt(np.mean((p - y_m) ** 2)))
    r2 = float(1 - np.sum((y_m - p) ** 2) / np.sum((y_m - y_m.mean()) ** 2))
    skill = 1 - mae / MAE_P
    return dict(mae=mae, rmse=rmse, r2=r2, skill=skill)


def train_one_seed(seed):
    """Exact replica of tune_kalido.py's train_one(), at the
    fixed best config, but with a controllable seed."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.backend.clear_session()

    m = build(BEST_UNITS, BEST_DROPOUT, BEST_L2)

    idx_e = FEATURES.index("E_max") if "E_max" in FEATURES else None

    if BEST_LAMBDA > 0 and idx_e is not None:
        E_tr = Xtr[:, -1, idx_e].astype(np.float32)
        E_va = Xva[:, -1, idx_e].astype(np.float32)

        def phys_loss(y_ext, y_pred):
            y = y_ext[:, 0:1]
            e = y_ext[:, 1:2]
            mse = tf.reduce_mean(tf.square(y - y_pred))
            reg = tf.reduce_mean(tf.square(tf.square(y_pred) - e))
            return mse + BEST_LAMBDA * reg

        y_ext_tr = np.column_stack([ytr, E_tr]).astype(np.float32)
        y_ext_va = np.column_stack([yva, E_va]).astype(np.float32)
        m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss=phys_loss)
        h = m.fit(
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
    else:
        m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
        h = m.fit(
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

    val_s = score(m, Xva, yva * DS_STD + DS_MEAN)
    test_s = score(m, Xte, yte_m)
    epochs_run = len(h.history["loss"])

    return m, dict(seed=seed, epochs=epochs_run,
                   val_mae=val_s["mae"], val_skill=val_s["skill"],
                   test_mae=test_s["mae"], test_rmse=test_s["rmse"],
                   test_r2=test_s["r2"], test_skill=test_s["skill"])


# ==========================================================
banner(f"MULTI-SEED RUN  ({len(SEEDS)} seeds)  "
       f"units={BEST_UNITS} dropout={BEST_DROPOUT} "
       f"L2={BEST_L2} lambda={BEST_LAMBDA}")

print(f"{'seed':>6}{'epochs':>8}{'val skill':>12}{'test MAE':>11}"
      f"{'test skill':>12}")
print("-" * 51)

runs = []
best_model = None
best_skill_so_far = -np.inf

for seed in SEEDS:
    model, r = train_one_seed(seed)
    runs.append(r)
    print(f"{seed:>6}{r['epochs']:>8}{r['val_skill']:>+12.4f}"
          f"{r['test_mae']:>11.3f}{r['test_skill']:>+12.4f}")
    if r["test_skill"] > best_skill_so_far:
        best_skill_so_far = r["test_skill"]
        best_model = model


# ==========================================================
banner("SUMMARY")

df = pd.DataFrame(runs)

mean_skill = float(df["test_skill"].mean())
std_skill  = float(df["test_skill"].std(ddof=1))
mean_mae   = float(df["test_mae"].mean())
std_mae    = float(df["test_mae"].std(ddof=1))
min_skill  = float(df["test_skill"].min())
max_skill  = float(df["test_skill"].max())

print(f"Persistence MAE                 : {MAE_P:.2f} m")
print(f"Test MAE   (mean +/- std)       : {mean_mae:.3f} +/- {std_mae:.3f} m")
print(f"Test skill (mean +/- std)       : {mean_skill:+.4f} +/- {std_skill:.4f}")
print(f"Test skill range                : [{min_skill:+.4f}, {max_skill:+.4f}]")
print(f"Ceiling (ridge probe)           : {CEILING_SKILL:+.4f}")
print(f"Fraction of ceiling (mean)      : "
      f"{100*mean_skill/CEILING_SKILL if mean_skill > 0 else 0:.0f}%")

print(f"\nSingle-seed result reported earlier : +0.0892")
diff = mean_skill - 0.0892
print(f"Multi-seed mean vs single-seed      : {diff:+.4f} "
      f"({'consistent' if abs(diff) < std_skill else 'notably different'})")

if std_skill < 0.03:
    print("\n  Low seed variance -- result looks stable.")
elif std_skill < 0.08:
    print("\n  Moderate seed variance -- comparable to Matagorda's spread "
          "(+-0.088). Report mean +/- std, not a single number.")
else:
    print("\n  High seed variance (> Matagorda's 0.088) -- treat the single-seed "
          "+0.089 result as indicative only, not confirmed.")


# ==========================================================
banner("SAVING")

results = {
    "tag": TAG,
    "config": {"units": BEST_UNITS, "dropout": BEST_DROPOUT,
               "l2": BEST_L2, "lambda": BEST_LAMBDA},
    "seeds": SEEDS,
    "persistence_mae": MAE_P,
    "ceiling_skill": CEILING_SKILL,
    "per_seed": runs,
    "mean_test_mae": mean_mae,
    "std_test_mae": std_mae,
    "mean_test_skill": mean_skill,
    "std_test_skill": std_skill,
    "min_test_skill": min_skill,
    "max_test_skill": max_skill,
    "fraction_of_ceiling_mean": (mean_skill / CEILING_SKILL
                                  if mean_skill > 0 else 0),
    "single_seed_reference_skill": 0.0892,
}

report_path = OUT_DIR / "multi_seed_kalido_results.json"
with open(report_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"  -> {report_path}")

if best_model is not None:
    best_model_path = OUT_DIR / f"lstm_{TAG}_multiseed_best.keras"
    best_model.save(best_model_path)
    print(f"  -> {best_model_path}  (best single seed, for reference only -- "
          f"use the mean+/-std number for reporting, not this model's score)")

# plot: skill per seed with mean +/- std band
fig, ax = plt.subplots(figsize=(7, 4.5))

x = np.arange(len(SEEDS))
skills = df["test_skill"].values

ax.bar(x, skills, color="#1D9E75", edgecolor="#333", alpha=0.85, label="per-seed skill")
ax.axhline(mean_skill, color="#7F77DD", lw=2, label=f"mean = {mean_skill:+.4f}")
ax.axhspan(mean_skill - std_skill, mean_skill + std_skill,
           color="#7F77DD", alpha=0.15, label=f"+/- 1 std = {std_skill:.4f}")
ax.axhline(0, color="#333", lw=0.5)
ax.axhline(CEILING_SKILL, ls="--", color="#c00", label=f"ceiling = {CEILING_SKILL:+.4f}")
ax.axhline(0.0892, ls=":", color="#888", label="single-seed reference = +0.0892")

ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in SEEDS])
ax.set_xlabel("seed")
ax.set_ylabel("test skill")
ax.set_title(f"Kalido v1 tuned config -- {len(SEEDS)}-seed skill spread")
ax.legend(fontsize=8, loc="best")
ax.grid(alpha=.3, axis="y")

plt.tight_layout()
fig_path = OUT_DIR / "multi_seed_kalido.png"
plt.savefig(fig_path, dpi=130)
print(f"  -> {fig_path}")

banner("NEXT")
print("Update the demo / report with:")
print(f"  Kalido tuned skill: {mean_skill:+.4f} +/- {std_skill:.4f} "
      f"(n={len(SEEDS)} seeds)")
print(f"  instead of the single-seed +0.0892 figure.")
print("If std_skill is large relative to mean_skill, consider adding")
print("more seeds (10+) before finalising numbers for the paper.")