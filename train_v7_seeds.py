"""
train_v7_seeds.py
===========================================================
WHY THIS EXISTS

The single-seed sweep in train_v7_full.py produced:

    lambda 0.00   skill +0.0855
    lambda 0.05   skill -0.1834
    lambda 0.10   skill +0.0189
    lambda 0.20   skill -0.0605
    lambda 0.50   skill +0.0602

That is not a dose-response curve. The smallest non-zero
lambda did the most damage and the largest did almost none.
A real constraint does not behave that way. The spread is
almost certainly run-to-run randomness: only 13.4% of rows
carry an active physics term, so the extra gradient perturbs
the optimisation path without changing what is learned.

One seed cannot tell a +0.02 effect from +0.02 of noise, so
the conclusion "physics gain = 0.0000" is not yet supported.

WHAT THIS SCRIPT DOES

1  FINER FEATURE SEARCH
   The importance ranking has a clear cliff:

       rank 1-6    15.4 13.0 8.5 7.3 5.3 4.5   storm peaks
       rank 7-9     2.4  1.8 1.4
       rank 10+     1.0 and below
       rank 25-27   negative -- pure noise

   k = 27 won on validation but had the worst overfit ratio
   (1.61) and includes three features with NEGATIVE
   importance. Values between 6 and 27 were never tested.

2  MULTI-SEED LAMBDA SWEEP
   Every lambda is trained N_SEEDS times. Reported as
   mean +/- std, with a paired comparison against lambda = 0
   using the same seeds. Paired matters: seed-to-seed variation
   is shared, so the difference is far less noisy than the
   individual numbers.

3  AN HONEST SIGNIFICANCE CHECK
   The physics effect is called real only if the mean paired
   difference exceeds 2 standard errors. Otherwise it is
   reported as indistinguishable from zero, which is a
   legitimate result given R2 = 0.061.

Runtime: roughly N_SEEDS x (len(K_SWEEP) + len(LAMBDAS)) fits.
With the defaults, about 45 short fits.

Run:
    cd /d "D:\\Shoeline Research"
    python train_v7_seeds.py
===========================================================
"""

import os
import sys
import json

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

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

TAG           = "v7_3mo"
SEASON_MONTHS = 3

N_SEEDS  = 5
SEEDS    = [42, 7, 123, 2024, 31]
K_SWEEP  = [6, 8, 12, 16, 20, 24]     # 27 excluded: 3 features score < 0
LAMBDAS  = [0.0, 0.05, 0.1, 0.3, 0.5]

LSTM_UNITS = 8
DROPOUT    = 0.4
L2_REG     = 0.02
EPOCHS     = 150
BATCH      = 256
LR         = 1e-3
PATIENCE   = 20


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


def block_index_int(dt, months):
    return ((dt.dt.year * 12 + (dt.dt.month - 1)) // months).astype(np.int64)


# ==========================================================
banner("LOADING")

d = np.load(os.path.join(OUT_DIR, f"lstm_sequences_{TAG}.npz"),
            allow_pickle=True)
with open(os.path.join(OUT_DIR, f"target_scale_{TAG}.json")) as f:
    cfg = json.load(f)

DS_MEAN = cfg["dS_mean_m"]
DS_STD  = cfg["dS_std_m"]
FEATURES = list(cfg["features"])

X_train, y_train = d["X_train"], d["y_train"]
X_val,   y_val   = d["X_val"],   d["y_val"]
X_test,  y_test  = d["X_test"],  d["y_test"]

y_val_m  = y_val  * DS_STD + DS_MEAN
y_test_m = y_test * DS_STD + DS_MEAN
MAE_P_VAL  = float(np.mean(np.abs(y_val_m)))
MAE_P_TEST = float(np.mean(np.abs(y_test_m)))
RMSE_P_TEST = float(np.sqrt(np.mean(y_test_m ** 2)))

print(f"train {X_train.shape} | val {X_val.shape} | test {X_test.shape}")
print(f"persistence  val MAE {MAE_P_VAL:.2f} | test MAE {MAE_P_TEST:.2f} m")

rank_path = os.path.join(OUT_DIR, f"feature_importance_{TAG}.csv")
if not os.path.exists(rank_path):
    sys.exit("ERROR: run train_v7_full.py first (needs the importance ranking)")
rank = pd.read_csv(rank_path)
ORDER = [FEATURES.index(f) for f in rank["feature"]]

print(f"\nfeature ranking loaded ({len(rank)} features)")
print(f"  top 6   : {', '.join(rank['feature'][:6])}")
neg = rank[rank["importance"] <= 0]["feature"].tolist()
print(f"  negative: {', '.join(neg) if neg else 'none'}")

nT = X_train.shape[1]


# ==========================================================
def build(n_feat):
    return Sequential([
        Input(shape=(nT, n_feat)),
        LSTM(LSTM_UNITS, kernel_regularizer=l2(L2_REG),
             recurrent_regularizer=l2(L2_REG)),
        Dropout(DROPOUT),
        Dense(1),
    ])


def score(model, X, y_m, cols):
    p = model.predict(X[:, :, cols], verbose=0).ravel() * DS_STD + DS_MEAN
    mae = float(np.mean(np.abs(p - y_m)))
    rmse = float(np.sqrt(np.mean((p - y_m) ** 2)))
    r2 = float(1 - np.sum((y_m - p) ** 2) / np.sum((y_m - y_m.mean()) ** 2))
    return mae, rmse, r2


def fit_plain(cols, seed):
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    m = build(len(cols))
    m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
    h = m.fit(X_train[:, :, cols], y_train,
              validation_data=(X_val[:, :, cols], y_val),
              epochs=EPOCHS, batch_size=BATCH, verbose=0,
              callbacks=[
                  EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                restore_best_weights=True, mode="min"),
                  ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=8, min_lr=1e-5, mode="min"),
              ])
    tr = float(np.min(h.history["loss"]))
    va = float(np.min(h.history["val_loss"]))
    return m, tr, va


# ==========================================================
banner(f"STAGE 1  Feature count, {N_SEEDS} seeds each")

print(f"{'k':>4}{'params':>9}{'val skill':>22}{'ratio':>8}")
print(f"{'':>4}{'':>9}{'mean +/- std':>22}")
print("-" * 45)

s1 = []
for k in K_SWEEP:
    cols = ORDER[:k]
    sk, rt = [], []
    for sd in SEEDS[:N_SEEDS]:
        m, tr, va = fit_plain(cols, sd)
        mae, _, _ = score(m, X_val, y_val_m, cols)
        sk.append(1 - mae / MAE_P_VAL)
        rt.append(va / max(tr, 1e-9))
    sk = np.array(sk)
    s1.append(dict(k=k, mean=sk.mean(), std=sk.std(ddof=1),
                   ratio=float(np.mean(rt))))
    print(f"{k:>4}{build(k).count_params():>9}"
          f"{sk.mean():>+12.4f} +/-{sk.std(ddof=1):>7.4f}"
          f"{np.mean(rt):>8.2f}")

S1 = pd.DataFrame(s1)
best_k = int(S1.loc[S1["mean"].idxmax(), "k"])
COLS = ORDER[:best_k]

print(f"\nbest k : {best_k}   "
      f"(single-seed run chose 27, which had ratio 1.61 and 3 "
      f"negative-importance features)")
print(f"kept   : {', '.join(rank['feature'][:best_k])}")
S1.to_csv(os.path.join(OUT_DIR, f"k_sweep_seeds_{TAG}.csv"), index=False)


# ==========================================================
banner("STAGE 2  Physics terms")

meta = pd.read_csv(os.path.join(OUT_DIR, f"sequence_metadata_{TAG}.csv"),
                   parse_dates=["block"])
with open(os.path.join(OUT_DIR, f"dean_verdict_{TAG}.json")) as f:
    vj = json.load(f)
C_FIT = vj["C_fitted"]
E_COL = vj.get("best_energy", "E_max")
R2_PHYS = vj.get("r2_physics")
cal = pd.read_csv(os.path.join(OUT_DIR, f"dean_calibration_{TAG}.csv"))

print(f"verdict {vj.get('verdict')} | E = {E_COL} | C = {C_FIT:.4f} | "
      f"R2 = {R2_PHYS:.4f}")

daily = pd.read_csv(os.path.join(OUT_DIR,
                    "ALL_transects_era5_DAILY_combined.csv"))
daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
daily = daily.dropna(subset=["date", "Hs_mean", "Hs_max"])
daily["grid"] = (daily["lat_grid"].round(2).astype(str) + "_"
                 + daily["lon_grid"].round(2).astype(str))
daily["bidx"] = block_index_int(daily["date"], SEASON_MONTHS)
gmap = daily.groupby("transect_id")["grid"].first().rename("grid").reset_index()
u = daily.drop_duplicates(subset=["grid", "date"]).copy()
u["E_mean"] = u["Hs_mean"] ** 2
u["E_max"] = u["Hs_max"] ** 2
Eblk = u.groupby(["grid", "bidx"]).agg(
    E_mean=("E_mean", "mean"), E_max=("E_max", "max")).reset_index()

meta["bidx"] = block_index_int(meta["block"], SEASON_MONTHS)
meta = meta.merge(gmap, on="transect_id", how="left")
meta = meta.merge(Eblk, on=["grid", "bidx"], how="left")
meta = meta.merge(cal[["transect_id", "a", "b", "physics_ok"]],
                  on="transect_id", how="left")
meta["a"] = meta["a"].fillna(0.0)
meta["b"] = meta["b"].fillna(0.0)
meta["physics_ok"] = meta["physics_ok"].fillna(0).astype(float)
meta["E_use"] = meta[E_COL].fillna(float(Eblk[E_COL].mean()))
meta["dt_years"] = meta["gap_months"] / 12.0


def pack(name, yz):
    g = meta[meta["split"] == name]
    if len(g) != len(yz):
        sys.exit(f"ERROR: {name} length mismatch {len(g)} vs {len(yz)}")
    return np.column_stack([
        yz, g["S_prev"].values, g["E_use"].values, g["dt_years"].values,
        g["a"].values, g["b"].values, g["physics_ok"].values,
    ]).astype(np.float32)


Y_train = pack("train", y_train)
Y_val   = pack("val",   y_val)
frac = float(Y_train[:, 6].mean())
print(f"rows with physics active : {100*frac:.1f}%")
print("Only this fraction receives a physics gradient, which is why a")
print("single seed cannot resolve the effect.")


def make_loss(lam, C):
    lam_t = tf.constant(lam, tf.float32)
    C_t = tf.constant(C, tf.float32)
    dsm = tf.constant(DS_MEAN, tf.float32)
    dss = tf.constant(DS_STD, tf.float32)

    def loss(y_ext, y_pred):
        mse = tf.reduce_mean(tf.square(y_ext[:, 0:1] - y_pred))
        if lam == 0.0:
            return mse
        S, E, dt = y_ext[:, 1:2], y_ext[:, 2:3], y_ext[:, 3:4]
        a, b, ok = y_ext[:, 4:5], y_ext[:, 5:6], y_ext[:, 6:7]
        dS_pred = y_pred * dss + dsm
        Eeq = a * S + b
        dS_phys = C_t * tf.sqrt(tf.maximum(E, 1e-9)) * (Eeq - E) * dt
        res = tf.square(dS_pred - dS_phys) / tf.square(dss)
        phys = tf.reduce_sum(res * ok) / (tf.reduce_sum(ok) + 1e-6)
        return mse + lam_t * phys
    return loss


def data_mse(y_ext, y_pred):
    return tf.reduce_mean(tf.square(y_ext[:, 0:1] - y_pred))


def fit_physics(lam, seed):
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)
    m = build(best_k)
    m.compile(optimizer=tf.keras.optimizers.Adam(LR),
              loss=make_loss(lam, C_FIT), metrics=[data_mse])
    h = m.fit(X_train[:, :, COLS], Y_train,
              validation_data=(X_val[:, :, COLS], Y_val),
              epochs=EPOCHS, batch_size=BATCH, verbose=0,
              callbacks=[
                  EarlyStopping(monitor="val_data_mse", patience=PATIENCE,
                                restore_best_weights=True, mode="min"),
                  ReduceLROnPlateau(monitor="val_data_mse", factor=0.5,
                                    patience=8, min_lr=1e-5, mode="min"),
              ])
    tr = float(np.min(h.history["data_mse"]))
    va = float(np.min(h.history["val_data_mse"]))
    return m, tr, va


# ==========================================================
banner(f"STAGE 3  Lambda sweep, {N_SEEDS} seeds each")

print(f"{'lambda':>8}{'test skill mean +/- std':>28}{'MAE':>9}{'ratio':>8}")
print("-" * 55)

per_seed = {}
rows = []
for lam in LAMBDAS:
    sk, ma, rt = [], [], []
    for sd in SEEDS[:N_SEEDS]:
        m, tr, va = fit_physics(lam, sd)
        mae, rmse, r2 = score(m, X_test, y_test_m, COLS)
        sk.append(1 - mae / MAE_P_TEST)
        ma.append(mae)
        rt.append(va / max(tr, 1e-9))
        if lam == 0.0 and sd == SEEDS[0]:
            m.save(os.path.join(OUT_DIR, f"lstm_baseline_seeds_{TAG}.keras"))
    per_seed[lam] = np.array(sk)
    sk = np.array(sk)
    rows.append(dict(lam=lam, skill_mean=sk.mean(), skill_std=sk.std(ddof=1),
                     mae_mean=float(np.mean(ma)), ratio=float(np.mean(rt))))
    print(f"{lam:>8.2f}{sk.mean():>+18.4f} +/-{sk.std(ddof=1):>7.4f}"
          f"{np.mean(ma):>9.2f}{np.mean(rt):>8.2f}")

R = pd.DataFrame(rows)


# ==========================================================
banner("PAIRED COMPARISON AGAINST LAMBDA = 0")

base = per_seed[0.0]
print(f"lambda 0 per seed : "
      f"{'  '.join(f'{v:+.4f}' for v in base)}")
print(f"lambda 0 spread   : {base.std(ddof=1):.4f}")
print("\nThat spread is the noise floor for any comparison below.\n")

print(f"{'lambda':>8}{'paired diff':>16}{'std err':>10}{'t':>8}  verdict")
print("-" * 56)
sig = []
for lam in LAMBDAS:
    if lam == 0.0:
        continue
    diff = per_seed[lam] - base
    md = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    tval = md / se if se > 0 else 0.0
    ok = abs(tval) > 2.0
    sig.append(dict(lam=lam, diff=md, se=se, t=tval, sig=ok))
    print(f"{lam:>8.2f}{md:>+16.4f}{se:>10.4f}{tval:>8.2f}  "
          f"{'REAL' if ok else 'not distinguishable'}")

S = pd.DataFrame(sig)
best_row = R.loc[R["skill_mean"].idxmax()]
any_sig = bool(S["sig"].any()) if len(S) else False


# ==========================================================
banner("FINAL RESULTS")

b0 = R[R["lam"] == 0.0].iloc[0]
print(f"{'model':<32}{'MAE (m)':>10}{'skill':>12}")
print("-" * 54)
print(f"{'persistence':<32}{MAE_P_TEST:>10.2f}{0.0:>12.4f}")
print(f"{'v7 untuned, 27 feat, 1 seed':<32}{9.14:>10.2f}{-0.1275:>+12.4f}")
print(f"{f'v7 tuned, {best_k} feat, {N_SEEDS} seeds':<32}"
      f"{b0['mae_mean']:>10.2f}{b0['skill_mean']:>+12.4f}")
if any_sig:
    print(f"{f'v7 + physics, lam {best_row.lam:g}':<32}"
          f"{best_row['mae_mean']:>10.2f}{best_row['skill_mean']:>+12.4f}")

print(f"\nbaseline skill : {b0['skill_mean']:+.4f} "
      f"+/- {b0['skill_std']:.4f}  ({N_SEEDS} seeds)")
print(f"overfit ratio  : {b0['ratio']:.2f}x")

print()
if any_sig:
    r = S.loc[S["t"].abs().idxmax()]
    print(f">>> Physics has a measurable effect at lambda {r['lam']:g}: "
          f"{r['diff']:+.4f} (t = {r['t']:.2f}).")
    print(">>> Report the full sweep with error bars, not the best value.")
else:
    print(">>> No lambda differs from 0 by more than 2 standard errors.")
    print(">>> The physics constraint neither helps nor harms accuracy on")
    print(">>> Matagorda, which is consistent with R2 = 0.061 and with")
    print(f">>> only {100*frac:.0f}% of rows carrying the term.")
    print(">>>")
    print(">>> This is a clean, reportable result. The apparent swings in")
    print(">>> the single-seed run were training randomness: lambda 0")
    print(f">>> alone varies by {base.std(ddof=1):.4f} across seeds.")
    print(">>> Test the prior where it is supposed to matter -- transfer")
    print(">>> to Kalido -- and keep both models for that comparison.")

R.to_csv(os.path.join(OUT_DIR, f"lambda_sweep_seeds_{TAG}.csv"), index=False)
if len(S):
    S.to_csv(os.path.join(OUT_DIR, f"lambda_significance_{TAG}.csv"),
             index=False)

with open(os.path.join(OUT_DIR, f"results_v7_seeds_{TAG}.json"), "w") as f:
    json.dump({
        "tag": TAG, "n_seeds": N_SEEDS, "seeds": SEEDS[:N_SEEDS],
        "persistence_mae": MAE_P_TEST, "persistence_rmse": RMSE_P_TEST,
        "best_k": best_k,
        "features_kept": list(rank["feature"][:best_k]),
        "baseline_skill_mean": float(b0["skill_mean"]),
        "baseline_skill_std": float(b0["skill_std"]),
        "baseline_mae": float(b0["mae_mean"]),
        "overfit_ratio": float(b0["ratio"]),
        "physics_r2": R2_PHYS,
        "physics_rows_frac": frac,
        "physics_significant": any_sig,
        "best_lambda": float(best_row["lam"]),
    }, f, indent=2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].errorbar(S1["k"], S1["mean"], yerr=S1["std"], fmt="o-",
               capsize=4, color="#7F77DD")
ax[0].axvline(best_k, ls="--", color="#999")
ax[0].axhline(0, ls=":", color="#c00")
ax[0].set_xlabel("features kept")
ax[0].set_ylabel("val skill")
ax[0].grid(alpha=.3)
ax[1].errorbar(R["lam"], R["skill_mean"], yerr=R["skill_std"], fmt="s-",
               capsize=4, color="#B8860B")
ax[1].axhline(b0["skill_mean"], ls="--", color="#999", label="lambda 0")
ax[1].axhline(0, ls=":", color="#c00", label="persistence")
ax[1].set_xlabel("lambda")
ax[1].set_ylabel("test skill")
ax[1].legend()
ax[1].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"train_v7_seeds_{TAG}.png"), dpi=130)

print(f"\nsaved: k_sweep_seeds_{TAG}.csv")
print(f"saved: lambda_sweep_seeds_{TAG}.csv")
print(f"saved: results_v7_seeds_{TAG}.json")
print(f"saved: train_v7_seeds_{TAG}.png")
banner("DONE")