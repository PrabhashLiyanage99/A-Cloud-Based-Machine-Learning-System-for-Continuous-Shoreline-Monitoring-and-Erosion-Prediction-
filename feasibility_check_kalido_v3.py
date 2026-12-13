"""
feasibility_check_kalido_v3.py
================================
Feasibility check for Kalido Beach PI-LSTM v2 data, BEFORE
spending time on full LSTM training.

Answers:
  1. Is there real signal in the features (beyond persistence)?
  2. Which features actually carry that signal?
  3. Is the train/val/test split distribution-consistent?
  4. Is it worth proceeding to train_kalido.py / tune_kalido.py?
  
Method:
  - Loads the v2 .npz sequences (already scaled) + metadata.
  - Flattens (lookback, features) -> single feature vector per sample
    (a lookback-aware linear model can still show if signal exists;
    LSTMs are needed to capture nonlinearity/sequence order, but if
    even a flattened Ridge probe can't beat persistence, that's a
    red flag worth knowing before training an LSTM).
  - Fits Ridge at several alphas (regularization strengths), reports
    val MAE / skill score for each -> "alpha-aware" hint.
  - Reports per-timestep-averaged feature correlation with target.
  - Reports basic distribution-shift diagnostics between splits.

Usage:
  cd "D:\\Shoeline Research"
  .venv\\Scripts\\activate
  py -3.12 feasibility_check_kalido_v3.py
"""

import os, sys, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# =============================================================
# CONFIG
# =============================================================
BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output")
PREFIX = "kalido_v2"

NPZ_PATH      = os.path.join(OUT_DIR, f"lstm_sequences_{PREFIX}.npz")
FEATLIST_PATH = os.path.join(OUT_DIR, f"feature_list_{PREFIX}.json")
SUMMARY_PATH  = os.path.join(OUT_DIR, f"{PREFIX}_data_summary.json")
TARGET_SCALE_PATH = os.path.join(OUT_DIR, f"target_scale_{PREFIX}.json")

ALPHAS = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]

# Thresholds for the final verdict (tune if needed)
MIN_SKILL_SCORE = 0.05   # >5% MAE improvement over persistence = signal exists
GOOD_SKILL_SCORE = 0.15  # >15% = comfortably worth an LSTM


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# =============================================================
# STAGE 0: Load everything
# =============================================================
def load_data():
    section("STAGE 0: Load v2 sequences + metadata")

    for p, name in [(NPZ_PATH, "sequences .npz"),
                    (FEATLIST_PATH, "feature list"),
                    (SUMMARY_PATH, "data summary")]:
        if not os.path.exists(p):
            print(f"  [ERROR] {name} not found: {p}")
            print("  -> Run combine_and_prepare_kalido_v2.py first.")
            sys.exit(1)

    npz = np.load(NPZ_PATH)
    Xtr, ytr = npz['X_train'], npz['y_train']
    Xva, yva = npz['X_val'],   npz['y_val']
    Xte, yte = npz['X_test'],  npz['y_test']

    with open(FEATLIST_PATH) as f:
        feature_cols = json.load(f)

    with open(SUMMARY_PATH) as f:
        summary = json.load(f)

    persist_mae = summary.get('persistence_mae', None)

    print(f"  Train: {Xtr.shape}   Val: {Xva.shape}   Test: {Xte.shape}")
    print(f"  Features ({len(feature_cols)}): {feature_cols}")
    print(f"  Persistence MAE (from summary): {persist_mae}")

    return Xtr, ytr, Xva, yva, Xte, yte, feature_cols, persist_mae, summary


# =============================================================
# STAGE 1: Persistence baselines (recompute independently)
# =============================================================
def persistence_baselines(ytr, yva, yte):
    section("STAGE 1: Persistence baselines (predict delta_s = 0)")

    p_train = float(np.mean(np.abs(ytr)))
    p_val   = float(np.mean(np.abs(yva)))
    p_test  = float(np.mean(np.abs(yte)))

    print(f"  Train MAE: {p_train:.3f} m")
    print(f"  Val   MAE: {p_val:.3f} m")
    print(f"  Test  MAE: {p_test:.3f} m")

    return p_train, p_val, p_test


# =============================================================
# STAGE 2: Ridge probe across alphas (flattened features)
# =============================================================
def ridge_probe(Xtr, ytr, Xva, yva, Xte, yte, p_val, p_test):
    section("STAGE 2: Ridge regression probe (flattened, alpha sweep)")

    ns_tr, lb, nf = Xtr.shape
    Xtr_flat = Xtr.reshape(ns_tr, lb * nf)
    Xva_flat = Xva.reshape(Xva.shape[0], lb * nf)
    Xte_flat = Xte.reshape(Xte.shape[0], lb * nf)

    print(f"  Flattened dim: {lb} timesteps x {nf} features = {lb*nf}")
    print(f"\n  {'alpha':>8s} | {'train MAE':>10s} | {'val MAE':>10s} | "
          f"{'val skill%':>10s} | {'test MAE':>10s} | {'test skill%':>11s}")
    print("  " + "-" * 70)

    results = []
    for alpha in ALPHAS:
        model = Ridge(alpha=alpha)
        model.fit(Xtr_flat, ytr)

        pred_tr = model.predict(Xtr_flat)
        pred_va = model.predict(Xva_flat)
        pred_te = model.predict(Xte_flat)

        mae_tr = mean_absolute_error(ytr, pred_tr)
        mae_va = mean_absolute_error(yva, pred_va)
        mae_te = mean_absolute_error(yte, pred_te)

        skill_va = (p_val - mae_va) / p_val * 100
        skill_te = (p_test - mae_te) / p_test * 100

        print(f"  {alpha:8.1f} | {mae_tr:10.3f} | {mae_va:10.3f} | "
              f"{skill_va:9.1f}% | {mae_te:10.3f} | {skill_te:10.1f}%")

        results.append({
            'alpha': alpha, 'mae_train': mae_tr, 'mae_val': mae_va,
            'mae_test': mae_te, 'skill_val': skill_va, 'skill_test': skill_te,
            'model': model,
        })

    best = max(results, key=lambda r: r['skill_val'])
    print(f"\n  Best alpha (by val skill): {best['alpha']}"
          f"  (val skill={best['skill_val']:.1f}%, test skill={best['skill_test']:.1f}%)")

    overfit_gap = best['mae_val'] - best['mae_train']
    print(f"  Train->Val MAE gap: {overfit_gap:.3f} m "
          f"({'small, OK' if overfit_gap < 0.3 * best['mae_train'] else 'large, watch overfitting'})")

    return results, best


# =============================================================
# STAGE 3: Per-feature correlation with target
# =============================================================
def feature_correlation(Xtr, ytr, feature_cols):
    section("STAGE 3: Per-feature correlation with target (train set)")

    # Average each feature across the lookback window per sample
    # (rough summary signal per feature, ignoring temporal order)
    Xtr_mean = Xtr.mean(axis=1)  # (samples, n_features)

    corrs = []
    for i, feat in enumerate(feature_cols):
        c = np.corrcoef(Xtr_mean[:, i], ytr)[0, 1]
        corrs.append((feat, c))

    corrs.sort(key=lambda x: -abs(x[1]))

    print(f"  {'feature':<20s} | {'|corr| with delta_s':>20s}")
    print("  " + "-" * 45)
    for feat, c in corrs:
        flag = "  <-- weak" if abs(c) < 0.03 else ""
        print(f"  {feat:<20s} | {c:>+.4f}{flag}")

    weak_feats = [f for f, c in corrs if abs(c) < 0.03]
    print(f"\n  {len(weak_feats)}/{len(feature_cols)} features have |corr| < 0.03 "
          f"(candidates to drop / re-engineer)")

    return corrs, weak_feats


# =============================================================
# STAGE 4: Distribution shift check across splits
# =============================================================
def distribution_shift(ytr, yva, yte):
    section("STAGE 4: Target distribution across splits")

    for name, arr in [('Train', ytr), ('Val', yva), ('Test', yte)]:
        print(f"  {name:<6s}: n={len(arr):4d}  mean={arr.mean():+.3f}  "
              f"std={arr.std():.3f}  min={arr.min():+.2f}  max={arr.max():+.2f}")

    mean_shift_va = abs(yva.mean() - ytr.mean())
    mean_shift_te = abs(yte.mean() - ytr.mean())
    std_ratio_va = yva.std() / ytr.std() if ytr.std() > 0 else np.nan
    std_ratio_te = yte.std() / ytr.std() if ytr.std() > 0 else np.nan

    print(f"\n  |mean shift| Train->Val:  {mean_shift_va:.3f} m")
    print(f"  |mean shift| Train->Test: {mean_shift_te:.3f} m")
    print(f"  std ratio Val/Train:  {std_ratio_va:.2f}")
    print(f"  std ratio Test/Train: {std_ratio_te:.2f}")

    warn = (mean_shift_va > 0.5 * ytr.std()) or (mean_shift_te > 0.5 * ytr.std())
    if warn:
        print("  ⚠️  Notable distribution shift between splits — "
              "results may be optimistic or pessimistic depending on period.")
    else:
        print("  ✅ Splits look reasonably consistent.")

    return warn


# =============================================================
# STAGE 5: Verdict
# =============================================================
def verdict(best_ridge, dist_warn, weak_feats, n_features):
    section("STAGE 5: Verdict")

    skill = best_ridge['skill_test'] / 100.0

    print(f"  Best linear-probe skill score (test): {skill*100:.1f}%")
    print(f"  Weak/dead features: {len(weak_feats)}/{n_features}")
    print(f"  Distribution shift warning: {'YES' if dist_warn else 'no'}")

    print()
    if skill >= GOOD_SKILL_SCORE:
        print("  ✅ STRONG SIGNAL — even a simple linear model beats persistence")
        print(f"     by {skill*100:.1f}%. LSTM is well justified; it should do")
        print("     at least this well, likely better via nonlinearity/sequence.")
        rec = "PROCEED to train_kalido.py"
    elif skill >= MIN_SKILL_SCORE:
        print("  🟡 MODERATE SIGNAL — some real signal exists, but it's modest.")
        print("     LSTM may help via nonlinear/sequential structure, but temper")
        print("     expectations; consider feature engineering on the weak")
        print("     features found in Stage 3 before / alongside training.")
        rec = "PROCEED CAUTIOUSLY to train_kalido.py, watch val skill closely"
    else:
        print("  ❌ WEAK/NO SIGNAL — linear probe barely beats or loses to")
        print("     persistence. An LSTM is unlikely to do much better without")
        print("     new features or more data. Revisit feature engineering")
        print("     (e.g. daily instead of monthly-block ERA5 aggregation,")
        print("     re-check the runoff data gap) before investing in tuning.")
        rec = "PAUSE — improve features/data before train_kalido.py"

    print(f"\n  RECOMMENDATION: {rec}")

    if len(weak_feats) > 0:
        print(f"\n  Consider dropping or re-engineering: {weak_feats}")

    return rec


# =============================================================
# MAIN
# =============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("KALIDO v3 FEASIBILITY CHECK")
    print("  Should we proceed to full LSTM training?")
    print("=" * 60)

    Xtr, ytr, Xva, yva, Xte, yte, feature_cols, persist_mae_summary, summary = load_data()

    p_train, p_val, p_test = persistence_baselines(ytr, yva, yte)

    results, best = ridge_probe(Xtr, ytr, Xva, yva, Xte, yte, p_val, p_test)

    corrs, weak_feats = feature_correlation(Xtr, ytr, feature_cols)

    dist_warn = distribution_shift(ytr, yva, yte)

    rec = verdict(best, dist_warn, weak_feats, len(feature_cols))

    # Save a small JSON report alongside the other outputs
    report = {
        'best_alpha': best['alpha'],
        'ridge_val_mae': best['mae_val'],
        'ridge_test_mae': best['mae_test'],
        'ridge_val_skill_pct': best['skill_val'],
        'ridge_test_skill_pct': best['skill_test'],
        'persistence_train_mae': p_train,
        'persistence_val_mae': p_val,
        'persistence_test_mae': p_test,
        'weak_features': weak_feats,
        'distribution_shift_warning': bool(dist_warn),
        'recommendation': rec,
    }
    report_path = os.path.join(OUT_DIR, f"feasibility_report_{PREFIX}.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n  Report saved -> {report_path}")
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)