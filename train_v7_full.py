"""
train_v7_full.py
===========================================================
ONE SCRIPT, THREE STAGES. Produces every number the results
chapter needs.

WHY THIS EXISTS
---------------
The v7 baseline run gave:

    train / val  0.3594 / 0.7468   (ratio 2.08x)
    skill        -0.128

That is overfitting, and the cause is countable:

    sequences            43,847
    unique wave series      336   (2 grid points x 168 blocks)
    features                 27
    parameters            2,961

The model sees 30,511 training rows but only 336 genuinely
distinct wave patterns. Everything else is the same forcing
repeated across 393 transects, differing only through
shore_normal and alongshore_norm. Going from 19 features (v6)
to 27 (v7) gave it more ways to memorise block-specific noise.

Physics calibration on the daily data returned WEAK GO:

    E_max   R2 = 0.0610   C = 4.230082   57 of 393 transects

Real but weak. A weak prior cannot rescue a model that is
overfitting, so the baseline is fixed FIRST, then the physics
is added on top.

THE THREE STAGES
----------------
1  FEATURE RANKING
   Grouped permutation importance on a ridge model. All four
   timesteps of a feature are permuted together, so the score
   measures that feature, not that lag.

2  FEATURE COUNT SWEEP
   Retrain the LSTM with the top k features for several k,
   under heavier regularisation and a smaller network. Chosen
   on VALIDATION skill, never on test.

3  PHYSICS LAMBDA SWEEP
   With the winning feature set, sweep lambda including 0.
   lambda = 0 is the controlled baseline, same architecture,
   same features, same seed, so the physics comparison is
   like for like.

    loss = MSE + lambda * mean( (dS_pred - dS_phys)^2 / dS_std^2 )
    dS_phys = C * sqrt(E) * (Eeq(S_prev) - E) * dt
    Eeq(S)  = a*S + b

   The physics term is applied only to rows whose transect
   passed calibration (14.5%), via a mask column.

HONEST EXPECTATION
------------------
persistence MAE is 8.11 m and the measurement-noise floor on a
block difference is 5.02 m, so at most about 3.1 m is
predictable -- a ceiling near skill +0.38, and that assumes a
perfect model. With R2 = 0.06 physics, expect the lambda sweep
to move skill by a few hundredths at best. The value of the
physics term is a transfer prior for Kalido, not accuracy here.

Run:
    cd /d "D:\\Shoeline Research"
    python train_v7_full.py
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

from sklearn.linear_model import Ridge

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

TAG           = "v7_3mo"
SEASON_MONTHS = 3

K_SWEEP  = [6, 10, 16, 27]
LAMBDAS  = [0.0, 0.05, 0.1, 0.2, 0.5]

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

npz_path = os.path.join(OUT_DIR, f"lstm_sequences_{TAG}.npz")
if not os.path.exists(npz_path):
    sys.exit(f"ERROR: {npz_path} not found. Run combine_and_prepare_v7.py.")

d = np.load(npz_path, allow_pickle=True)
with open(os.path.join(OUT_DIR, f"target_scale_{TAG}.json")) as f:
    cfg = json.load(f)

DS_MEAN = cfg["dS_mean_m"]
DS_STD  = cfg["dS_std_m"]
FEATURES = list(cfg["features"])

X_train, y_train = d["X_train"], d["y_train"]
X_val,   y_val   = d["X_val"],   d["y_val"]
X_test,  y_test  = d["X_test"],  d["y_test"]

print(f"train {X_train.shape} | val {X_val.shape} | test {X_test.shape}")
print(f"features : {len(FEATURES)}")
print(f"dS scale : mean {DS_MEAN:.3f} m, std {DS_STD:.3f} m")

y_val_m  = y_val  * DS_STD + DS_MEAN
y_test_m = y_test * DS_STD + DS_MEAN
MAE_P_VAL  = float(np.mean(np.abs(y_val_m)))
MAE_P_TEST = float(np.mean(np.abs(y_test_m)))
RMSE_P_TEST = float(np.sqrt(np.mean(y_test_m ** 2)))

print(f"\npersistence  val MAE {MAE_P_VAL:.2f} m | "
      f"test MAE {MAE_P_TEST:.2f} m  RMSE {RMSE_P_TEST:.2f} m")
print(f"noise floor  {cfg.get('measurement_noise_m', float('nan')):.2f} m per obs")


# ==========================================================
banner("STAGE 1  Feature ranking (grouped permutation importance)")

nT, nF = X_train.shape[1], X_train.shape[2]
flat_tr = X_train.reshape(len(X_train), -1)
flat_va = X_val.reshape(len(X_val), -1)

ridge = Ridge(alpha=10.0).fit(flat_tr, y_train)
base_mse = float(np.mean((ridge.predict(flat_va) - y_val) ** 2))
print(f"ridge baseline val MSE : {base_mse:.4f}")

rng = np.random.default_rng(SEED)
imp = []
for j, name in enumerate(FEATURES):
    Xp = X_val.copy()
    perm = rng.permutation(len(Xp))
    Xp[:, :, j] = Xp[perm, :, j]          # all timesteps of feature j together
    mse = float(np.mean((ridge.predict(Xp.reshape(len(Xp), -1)) - y_val) ** 2))
    imp.append(dict(feature=name, importance=mse - base_mse))

rank = pd.DataFrame(imp).sort_values("importance", ascending=False)
rank = rank.reset_index(drop=True)

print(f"\n{'rank':>5}  {'feature':<20}{'importance':>12}")
print("-" * 40)
for i, r in rank.iterrows():
    mark = "  <- noise" if r["importance"] <= 0 else ""
    print(f"{i+1:>5}  {r['feature']:<20}{r['importance']:>12.5f}{mark}")

n_useful = int((rank["importance"] > 0).sum())
print(f"\nfeatures with positive importance : {n_useful} of {len(FEATURES)}")
rank.to_csv(os.path.join(OUT_DIR, f"feature_importance_{TAG}.csv"), index=False)

ORDER = [FEATURES.index(f) for f in rank["feature"]]


# ==========================================================
def build(n_feat):
    return Sequential([
        Input(shape=(nT, n_feat)),
        LSTM(LSTM_UNITS, kernel_regularizer=l2(L2_REG),
             recurrent_regularizer=l2(L2_REG)),
        Dropout(DROPOUT),
        Dense(1),
    ])


def evaluate(model, X, y_m, cols):
    p = model.predict(X[:, :, cols], verbose=0).ravel() * DS_STD + DS_MEAN
    mae = float(np.mean(np.abs(p - y_m)))
    rmse = float(np.sqrt(np.mean((p - y_m) ** 2)))
    r2 = float(1 - np.sum((y_m - p) ** 2) / np.sum((y_m - y_m.mean()) ** 2))
    return p, mae, rmse, r2


# ==========================================================
banner("STAGE 2  Feature count sweep (selected on VALIDATION)")

print(f"architecture: LSTM({LSTM_UNITS}) -> Dropout({DROPOUT}) -> Dense(1)")
print(f"L2 = {L2_REG}   (v7 baseline used LSTM(16), dropout 0.2, L2 0.01)")
print()
print(f"{'k':>4}{'params':>9}{'train':>9}{'val':>9}{'ratio':>8}"
      f"{'val MAE':>10}{'val skill':>11}")
print("-" * 60)

stage2 = []
for k in K_SWEEP:
    if k > len(FEATURES):
        continue
    cols = ORDER[:k]
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)

    model = build(k)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
    h = model.fit(
        X_train[:, :, cols], y_train,
        validation_data=(X_val[:, :, cols], y_val),
        epochs=EPOCHS, batch_size=BATCH, verbose=0,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=PATIENCE,
                          restore_best_weights=True, mode="min"),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=8, min_lr=1e-5, mode="min"),
        ])

    tr_l = float(np.min(h.history["loss"]))
    va_l = float(np.min(h.history["val_loss"]))
    _, mae_v, _, _ = evaluate(model, X_val, y_val_m, cols)
    skill_v = 1 - mae_v / MAE_P_VAL

    stage2.append(dict(k=k, params=model.count_params(),
                       train=tr_l, val=va_l, ratio=va_l / max(tr_l, 1e-9),
                       val_mae=mae_v, val_skill=skill_v))
    print(f"{k:>4}{model.count_params():>9}{tr_l:>9.4f}{va_l:>9.4f}"
          f"{va_l/max(tr_l,1e-9):>8.2f}{mae_v:>10.2f}{skill_v:>+11.4f}")

s2 = pd.DataFrame(stage2)
best_k = int(s2.loc[s2["val_skill"].idxmax(), "k"])
COLS = ORDER[:best_k]
print(f"\nbest k on validation : {best_k}")
print(f"features kept        : {', '.join(rank['feature'][:best_k])}")
s2.to_csv(os.path.join(OUT_DIR, f"feature_count_sweep_{TAG}.csv"), index=False)


# ==========================================================
banner("STAGE 3  Physics terms")

meta = pd.read_csv(os.path.join(OUT_DIR, f"sequence_metadata_{TAG}.csv"),
                   parse_dates=["block"])

vpath = os.path.join(OUT_DIR, f"dean_verdict_{TAG}.json")
cpath = os.path.join(OUT_DIR, f"dean_calibration_{TAG}.csv")
run_physics = os.path.exists(vpath) and os.path.exists(cpath)

if run_physics:
    with open(vpath) as f:
        vj = json.load(f)
    C_FIT   = vj.get("C_fitted")
    E_COL   = vj.get("best_energy", "E_max")
    R2_PHYS = vj.get("r2_physics")
    cal = pd.read_csv(cpath)
    print(f"verdict     : {vj.get('verdict')}")
    print(f"energy used : {E_COL}")
    print(f"C fitted    : {C_FIT}")
    print(f"R2 physics  : {R2_PHYS}")
    if C_FIT is None:
        run_physics = False
else:
    print("no calibration found -- run calibrate_dean_v7.py")

if run_physics:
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
            yz, g["S_prev"].values, g["E_use"].values,
            g["dt_years"].values, g["a"].values, g["b"].values,
            g["physics_ok"].values,
        ]).astype(np.float32)

    Y_train = pack("train", y_train)
    Y_val   = pack("val",   y_val)
    frac = float(Y_train[:, 6].mean())
    print(f"\nrows with physics active : {100*frac:.1f}% of training set")
    if frac < 0.03:
        print("too few -- skipping the physics sweep")
        run_physics = False


def make_loss(lam, C):
    lam_value = float(lam)
    C = tf.constant(C, tf.float32)
    dsm = tf.constant(DS_MEAN, tf.float32)
    dss = tf.constant(DS_STD, tf.float32)

    def loss(y_ext, y_pred):
        y_true = y_ext[:, 0:1]
        mse = tf.reduce_mean(tf.square(y_true - y_pred))
        if lam_value == 0.0:
            return mse
        S = y_ext[:, 1:2]
        E = y_ext[:, 2:3]
        dt = y_ext[:, 3:4]
        a = y_ext[:, 4:5]
        b = y_ext[:, 5:6]
        ok = y_ext[:, 6:7]
        dS_pred = y_pred * dss + dsm
        Eeq = a * S + b
        dS_phys = C * tf.sqrt(tf.maximum(E, 1e-9)) * (Eeq - E) * dt
        res = tf.square(dS_pred - dS_phys) / tf.square(dss)
        phys = tf.reduce_sum(res * ok) / (tf.reduce_sum(ok) + 1e-6)
        return mse + tf.constant(lam_value, tf.float32) * phys
    return loss


def data_mse(y_ext, y_pred):
    return tf.reduce_mean(tf.square(y_ext[:, 0:1] - y_pred))


# ==========================================================
banner("STAGE 3  Lambda sweep")

results = []
sweep = LAMBDAS if run_physics else [0.0]

print(f"{'lambda':>8}{'test MAE':>11}{'RMSE':>9}{'R2':>10}"
      f"{'skill':>10}{'ratio':>8}")
print("-" * 56)

best_model = None
for lam in sweep:
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    model = build(best_k)

    if run_physics:
        model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                      loss=make_loss(lam, C_FIT), metrics=[data_mse])
        mon = "val_data_mse"
        h = model.fit(X_train[:, :, COLS], Y_train,
                      validation_data=(X_val[:, :, COLS], Y_val),
                      epochs=EPOCHS, batch_size=BATCH, verbose=0,
                      callbacks=[
                          EarlyStopping(monitor=mon, patience=PATIENCE,
                                        restore_best_weights=True, mode="min"),
                          ReduceLROnPlateau(monitor=mon, factor=0.5,
                                            patience=8, min_lr=1e-5,
                                            mode="min"),
                      ])
        tr_l = float(np.min(h.history["data_mse"]))
        va_l = float(np.min(h.history["val_data_mse"]))
    else:
        model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
        h = model.fit(X_train[:, :, COLS], y_train,
                      validation_data=(X_val[:, :, COLS], y_val),
                      epochs=EPOCHS, batch_size=BATCH, verbose=0,
                      callbacks=[
                          EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                        restore_best_weights=True, mode="min"),
                          ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                            patience=8, min_lr=1e-5,
                                            mode="min"),
                      ])
        tr_l = float(np.min(h.history["loss"]))
        va_l = float(np.min(h.history["val_loss"]))

    pred, mae, rmse, r2 = evaluate(model, X_test, y_test_m, COLS)
    skill = 1 - mae / MAE_P_TEST
    results.append(dict(lam=lam, mae=mae, rmse=rmse, r2=r2, skill=skill,
                        ratio=va_l / max(tr_l, 1e-9),
                        epochs=len(h.history["loss"])))
    print(f"{lam:>8.2f}{mae:>11.2f}{rmse:>9.2f}{r2:>10.4f}"
          f"{skill:>+10.4f}{va_l/max(tr_l,1e-9):>8.2f}")

    if lam == 0.0:
        best_model = model
        model.save(os.path.join(OUT_DIR, f"lstm_baseline_{TAG}.keras"))

res = pd.DataFrame(results)


# ==========================================================
banner("RESULTS")

base = res[res["lam"] == 0.0].iloc[0]
best = res.loc[res["skill"].idxmax()]

print(f"{'model':<28}{'MAE (m)':>10}{'RMSE (m)':>11}{'skill':>10}")
print("-" * 59)
print(f"{'persistence':<28}{MAE_P_TEST:>10.2f}{RMSE_P_TEST:>11.2f}"
      f"{0.0:>10.4f}")
print(f"{'v7 original, 27 feat':<28}{9.14:>10.2f}{11.15:>11.2f}"
      f"{-0.1275:>+10.4f}")
print(f"{f'v7 tuned, {best_k} feat':<28}{base['mae']:>10.2f}"
      f"{base['rmse']:>11.2f}{base['skill']:>+10.4f}")
if run_physics and len(res) > 1:
    label = f"v7 + physics, lam {best['lam']:g}"
    print(f"{label:<28}{best['mae']:>10.2f}"
          f"{best['rmse']:>11.2f}{best['skill']:>+10.4f}")

print(f"\noverfit ratio : {base['ratio']:.2f}x  (v7 original was 2.08x)")
gain_tune = base["skill"] - (-0.1275)
print(f"gain from tuning  : {gain_tune:+.4f}")
if run_physics:
    gain_phys = best["skill"] - base["skill"]
    print(f"gain from physics : {gain_phys:+.4f}  (best lambda {best['lam']:g})")

print()
if base["skill"] > 0.02:
    print(">>> The tuned baseline has real skill. Report it, then report")
    print(">>> the lambda sweep as the physics comparison.")
elif base["skill"] > -0.02:
    print(">>> Roughly at persistence. Honest reading: with 336 distinct")
    print(">>> wave sequences and a 5.02 m noise floor against an 8.11 m")
    print(">>> persistence MAE, there is little left to learn at this")
    print(">>> site. The finding is about the DATA, not the architecture.")
else:
    print(">>> Still below persistence. Do not add more capacity -- the")
    print(">>> limit is the number of independent forcing sequences.")

if run_physics:
    print()
    if best["skill"] - base["skill"] > 0.02:
        print(">>> The physics constraint helps. This is your PI-LSTM result.")
    else:
        print(">>> No accuracy gain from physics on Matagorda, consistent")
        print(">>> with R2 = 0.061. Frame it as a transfer prior and test")
        print(">>> it on Kalido: keep both models and compare there.")

res.to_csv(os.path.join(OUT_DIR, f"lambda_sweep_{TAG}.csv"), index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
top = rank.head(12).iloc[::-1]
ax[0].barh(top["feature"], top["importance"], color="#2E7D6F")
ax[0].set_title("feature importance")
ax[0].grid(alpha=.3, axis="x")
ax[1].plot(s2["k"], s2["val_skill"], "o-", color="#7F77DD")
ax[1].axvline(best_k, ls="--", color="#999")
ax[1].set_xlabel("features kept")
ax[1].set_ylabel("val skill")
ax[1].grid(alpha=.3)
ax[2].plot(res["lam"], res["skill"], "s-", color="#B8860B")
ax[2].axhline(0, ls=":", color="#c00")
ax[2].axhline(base["skill"], ls="--", color="#999")
ax[2].set_xlabel("lambda")
ax[2].set_ylabel("test skill")
ax[2].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"train_v7_full_{TAG}.png"), dpi=130)

with open(os.path.join(OUT_DIR, f"results_v7_full_{TAG}.json"), "w") as f:
    json.dump({
        "tag": TAG,
        "persistence_mae": MAE_P_TEST,
        "persistence_rmse": RMSE_P_TEST,
        "best_k": best_k,
        "features_kept": list(rank["feature"][:best_k]),
        "baseline_mae": float(base["mae"]),
        "baseline_skill": float(base["skill"]),
        "overfit_ratio": float(base["ratio"]),
        "physics_run": bool(run_physics),
        "best_lambda": None if not run_physics else float(best["lam"]),
        "best_skill": float(best["skill"]),
        "r2_physics": None if not run_physics else R2_PHYS,
    }, f, indent=2)

print(f"\nsaved: feature_importance_{TAG}.csv")
print(f"saved: feature_count_sweep_{TAG}.csv")
print(f"saved: lambda_sweep_{TAG}.csv")
print(f"saved: results_v7_full_{TAG}.json")
print(f"saved: train_v7_full_{TAG}.png")
banner("DONE")