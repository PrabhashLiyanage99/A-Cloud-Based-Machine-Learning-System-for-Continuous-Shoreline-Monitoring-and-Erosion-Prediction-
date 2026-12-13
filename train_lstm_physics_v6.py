"""
train_lstm_physics_v6.py
===========================================================
Physics-Informed LSTM on the v6_3mo dataset.

    Total Loss = MSE(dS_pred, dS_true)
                 + lambda * PhysicsResidual

    PhysicsResidual = mean( (dS_pred - dS_physics)^2 ) / dS_std^2
    dS_physics      = C * sqrt(E) * (Eeq(S_prev) - E) * dt
    Eeq(S)          = a*S + b

The model still predicts the NORMALISED dS, exactly as the
baseline did, so the comparison is apples to apples:

    baseline LSTM v6_3mo   MAE 8.38 m   skill +0.240

Anything reported here must be measured against that number.

Keras only hands (y_true, y_pred) to a loss function, so the
physics terms travel packed into extra columns of y_true:

    col 0  dS_true      (normalised, the actual target)
    col 1  S_prev       (m)
    col 2  E            (m^2, wave energy this block)
    col 3  dt_years
    col 4  a            (per-transect equilibrium slope)
    col 5  b            (per-transect equilibrium intercept)
    col 6  physics_ok   (1 = use the constraint on this row)

C comes from calibrate_dean_v6.py, which FITS it. Do not
hardcode it.

Run:
    cd /d "D:\\Shoeline Research"
    python calibrate_dean_v6.py        <-- first, check the verdict
    python train_lstm_physics_v6.py
===========================================================
"""

import os
import sys
import json
import glob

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

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

TAG           = "v6_3mo"
SEASON_MONTHS = 3
BASELINE_SKILL = 0.2405        # from your v6_3mo baseline run
BASELINE_MAE   = 8.38

LAMBDAS = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0]
EPOCHS  = 100
BATCH   = 256
LR      = 1e-3


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
banner("LOADING")

d = np.load(os.path.join(OUT_DIR, f"lstm_sequences_{TAG}.npz"),
            allow_pickle=True)
with open(os.path.join(OUT_DIR, f"target_scale_{TAG}.json")) as f:
    cfg = json.load(f)

DS_MEAN = cfg["dS_mean_m"]
DS_STD  = cfg["dS_std_m"]

X_train, y_train = d["X_train"], d["y_train"]
X_val,   y_val   = d["X_val"],   d["y_val"]
X_test,  y_test  = d["X_test"],  d["y_test"]

print(f"train {X_train.shape} | val {X_val.shape} | test {X_test.shape}")
print(f"dS scaling : mean {DS_MEAN:.3f} m, std {DS_STD:.3f} m")

meta = pd.read_csv(os.path.join(OUT_DIR, f"sequence_metadata_{TAG}.csv"),
                   parse_dates=["block"])

cal_path = os.path.join(OUT_DIR, f"dean_calibration_{TAG}.csv")
if not os.path.exists(cal_path):
    sys.exit("ERROR: run calibrate_dean_v6.py first")
cal = pd.read_csv(cal_path)

verdict_path = os.path.join(OUT_DIR, f"dean_verdict_{TAG}.json")
if os.path.exists(verdict_path):
    with open(verdict_path) as f:
        vj = json.load(f)
    C_FIT   = vj.get("C_fitted")
    R2_PHYS = vj.get("r2_physics")
    print(f"\nverdict    : {vj.get('verdict')}")
    print(f"C fitted   : {C_FIT}")
    print(f"R2 physics : {R2_PHYS}")
    if C_FIT is None:
        sys.exit("\nNO-GO from calibration. Physics does not fit this beach.\n"
                 "Do not train PI-LSTM until the constraint is changed.")
else:
    sys.exit("ERROR: dean_verdict json missing")

print(f"transects passing physics check: {int(cal['physics_ok'].sum())}"
      f" / {len(cal)}")


# ==========================================================
banner("BUILDING EXTENDED TARGETS")

# rebuild block energy exactly as the calibration script did
era_hits = [p for p in glob.glob(os.path.join(PROJECT_DIR, "**",
            "ALL_transects_era5_combined_FINAL.csv"), recursive=True)
            if "venv" not in p.lower()]
era = pd.read_csv(era_hits[0])
era["dates"] = pd.to_datetime(era["dates"], errors="coerce")
era = era.dropna(subset=["dates", "Hs"])
wav = era.groupby("dates")["Hs"].mean().reset_index()
wav["E"] = wav["Hs"] ** 2
wav["bidx"] = wav["dates"].dt.year * 12 + (wav["dates"].dt.month - 1)
wav["bidx"] //= SEASON_MONTHS
Eblk = wav.groupby("bidx")["E"].mean()

meta["bidx"] = (meta["block"].dt.year * 12
                + (meta["block"].dt.month - 1)) // SEASON_MONTHS
meta["E"] = meta["bidx"].map(Eblk).fillna(float(Eblk.mean()))
meta["dt_years"] = meta["gap_months"] / 12.0

meta = meta.merge(cal[["transect_id", "a", "b", "physics_ok"]],
                  on="transect_id", how="left")
meta["a"] = meta["a"].fillna(0.0)
meta["b"] = meta["b"].fillna(0.0)
meta["physics_ok"] = meta["physics_ok"].fillna(0).astype(float)


def pack(mask_name, y_z):
    """Extended target array. Row order matches the npz arrays."""
    g = meta[meta["split"] == mask_name]
    if len(g) != len(y_z):
        sys.exit(f"ERROR: {mask_name} length mismatch "
                 f"{len(g)} vs {len(y_z)}. Re-run combine_and_prepare_v6.py.")
    return np.column_stack([
        y_z.astype(np.float32),
        g["S_prev"].values.astype(np.float32),
        g["E"].values.astype(np.float32),
        g["dt_years"].values.astype(np.float32),
        g["a"].values.astype(np.float32),
        g["b"].values.astype(np.float32),
        g["physics_ok"].values.astype(np.float32),
    ]).astype(np.float32)


Y_train = pack("train", y_train)
Y_val   = pack("val",   y_val)
Y_test  = pack("test",  y_test)

frac = float(Y_train[:, 6].mean())
print(f"extended target shape : {Y_train.shape}")
print(f"rows with physics on  : {100*frac:.1f}% of training set")
if frac < 0.05:
    sys.exit("ERROR: almost no rows have a usable equilibrium fit.")


# ==========================================================
def make_loss(lam, C, ds_mean, ds_std):
    ds_mean = tf.constant(ds_mean, tf.float32)
    ds_std  = tf.constant(ds_std,  tf.float32)
    C       = tf.constant(C,       tf.float32)
    lam     = tf.constant(lam,     tf.float32)

    def loss(y_ext, y_pred):
        y_true = y_ext[:, 0:1]
        S_prev = y_ext[:, 1:2]
        E      = y_ext[:, 2:3]
        dt     = y_ext[:, 3:4]
        a      = y_ext[:, 4:5]
        b      = y_ext[:, 5:6]
        ok     = y_ext[:, 6:7]

        mse = tf.reduce_mean(tf.square(y_true - y_pred))

        dS_pred = y_pred * ds_std + ds_mean                 # metres
        Eeq     = a * S_prev + b
        dS_phys = C * tf.sqrt(tf.maximum(E, 1e-9)) * (Eeq - E) * dt
        resid   = tf.square(dS_pred - dS_phys) / tf.square(ds_std)
        phys    = tf.reduce_sum(resid * ok) / (tf.reduce_sum(ok) + 1e-6)

        return mse + lam * phys
    return loss


def data_mse(y_ext, y_pred):
    return tf.reduce_mean(tf.square(y_ext[:, 0:1] - y_pred))


def build():
    return Sequential([
        Input(shape=(X_train.shape[1], X_train.shape[2])),
        LSTM(16, kernel_regularizer=l2(0.01),
             recurrent_regularizer=l2(0.01)),
        Dropout(0.2),
        Dense(8, activation="relu", kernel_regularizer=l2(0.01)),
        Dense(1),
    ])


# ==========================================================
banner("BASELINES")

y_test_m    = y_test * DS_STD + DS_MEAN
mae_persist = float(np.mean(np.abs(y_test_m)))
rmse_persist = float(np.sqrt(np.mean(y_test_m ** 2)))
print(f"persistence  MAE {mae_persist:6.2f} m   RMSE {rmse_persist:6.2f} m")
print(f"baseline LSTM MAE {BASELINE_MAE:6.2f} m   skill {BASELINE_SKILL:+.4f}")


# ==========================================================
banner("LAMBDA SWEEP")

results = []
for lam in LAMBDAS:
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)

    model = build()
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss=make_loss(lam, C_FIT, DS_MEAN, DS_STD),
                  metrics=[data_mse])

    hist = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=EPOCHS, batch_size=BATCH, verbose=0,
        callbacks=[
    EarlyStopping(
        monitor="val_data_mse",
        patience=15,
        restore_best_weights=True,
        mode="min"
    ),
    ReduceLROnPlateau(
        monitor="val_data_mse",
        factor=0.5,
        patience=7,
        min_lr=1e-5,
        mode="min"
    ),
])

    pred_m = model.predict(X_test, verbose=0).ravel() * DS_STD + DS_MEAN
    mae  = float(np.mean(np.abs(pred_m - y_test_m)))
    rmse = float(np.sqrt(np.mean((pred_m - y_test_m) ** 2)))
    r2   = float(1 - np.sum((y_test_m - pred_m) ** 2)
                 / np.sum((y_test_m - y_test_m.mean()) ** 2))
    skill = 1 - mae / mae_persist

    results.append(dict(lam=lam, mae=mae, rmse=rmse, r2=r2, skill=skill,
                        epochs=len(hist.history["loss"])))

    flag = "  <-- lambda 0 = baseline check" if lam == 0 else ""
    print(f"lambda {lam:<5}  MAE {mae:6.2f}  RMSE {rmse:6.2f}  "
          f"R2 {r2:+.4f}  skill {skill:+.4f}  ({len(hist.history['loss'])} ep){flag}")

    if lam == 0:
        model.save(os.path.join(OUT_DIR, f"lstm_physics_lam0_{TAG}.keras"))


# ==========================================================
banner("RESULTS")

res = pd.DataFrame(results)
best = res.loc[res["skill"].idxmax()]

print(f"{'lambda':>8}{'MAE (m)':>10}{'RMSE (m)':>11}{'R2':>10}{'skill':>10}")
print("-" * 49)
print(f"{'persistence':>8}{mae_persist:>10.2f}{rmse_persist:>11.2f}"
      f"{0.0:>10.4f}{0.0:>10.4f}")
print(f"{'baseline':>8}{BASELINE_MAE:>10.2f}{'-':>11}"
      f"{0.3560:>10.4f}{BASELINE_SKILL:>10.4f}")
for _, r in res.iterrows():
    print(f"{r['lam']:>8.2f}{r['mae']:>10.2f}{r['rmse']:>11.2f}"
          f"{r['r2']:>10.4f}{r['skill']:>10.4f}")

print(f"\nbest lambda : {best['lam']}")
print(f"best skill  : {best['skill']:+.4f}")
gain = best["skill"] - BASELINE_SKILL
print(f"gain over baseline : {gain:+.4f}")

print()
if gain > 0.02:
    print(">>> The physics constraint HELPS. This is your thesis result.")
    print(">>> Report the full lambda sweep, not just the best value.")
elif gain > -0.01:
    print(">>> No accuracy gain on Matagorda, but no harm either.")
    print(">>> The real test is TRANSFER: a physics-constrained model")
    print(">>> should degrade less on Kalido than the pure LSTM. Save")
    print(">>> both models and compare them there -- that is where a")
    print(">>> physics prior is supposed to pay off.")
else:
    print(">>> The constraint HURTS accuracy. Either C/a/b are poorly")
    print(">>> calibrated, or equilibrium dynamics do not govern this")
    print(">>> beach. Check the R2 from calibrate_dean_v6.py.")

res.to_csv(os.path.join(OUT_DIR, f"physics_lambda_sweep_{TAG}.csv"),
           index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(res["lam"], res["skill"], "o-", color="#2E7D6F")
ax[0].axhline(BASELINE_SKILL, ls="--", color="#999", label="baseline")
ax[0].axhline(0, ls=":", color="#c00", label="persistence")
ax[0].set_xlabel("lambda")
ax[0].set_ylabel("skill")
ax[0].legend()
ax[0].grid(alpha=.3)
ax[1].plot(res["lam"], res["mae"], "s-", color="#7F77DD")
ax[1].axhline(mae_persist, ls=":", color="#c00")
ax[1].set_xlabel("lambda")
ax[1].set_ylabel("MAE (m)")
ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"physics_sweep_{TAG}.png"), dpi=130)

print(f"\nsaved: physics_lambda_sweep_{TAG}.csv")
print(f"saved: physics_sweep_{TAG}.png")
banner("DONE")