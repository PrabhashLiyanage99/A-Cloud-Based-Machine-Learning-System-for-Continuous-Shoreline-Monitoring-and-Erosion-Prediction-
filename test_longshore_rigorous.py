"""
test_longshore_rigorous.py
===========================================================
WHY THIS EXISTS
---------------
test_longshore_physics.py reported:

    longshore divergence  -dQs/dx     r = -0.5802
    alongshore position (CONTROL)     r = +0.5891   <-- higher

The control variable is nothing but "how far along the beach
are you". It contains zero physics. When a pure position index
explains the erosion trend BETTER than the physics does, the
physics correlation may be entirely spurious: both are smooth
functions of position, and the erosion trend is also smooth, so
everything correlates with everything.

The smoothing results confirmed the problem rather than solving
it. r rose from -0.58 to -0.83 as the smoothing window grew to
+/-30 transects (+/-1.5 km). Smoothing strips out local detail
and leaves only the large-scale spatial gradient, so a higher r
after heavy smoothing is evidence OF spatial confounding.

FOUR TESTS THAT ACTUALLY SETTLE IT
----------------------------------
1  PARTIAL CORRELATION
   r(divergence, trend | alongshore position). Removes the
   shared dependence on position.

2  DETRENDED RESIDUALS
   Fit a polynomial in alongshore position to the trend, then
   ask whether divergence explains what is left. If the physics
   is real it should predict local departures, not just the
   overall gradient.

3  SPATIAL BLOCK CROSS-VALIDATION
   Split the beach into contiguous blocks. Fit on some, predict
   the others. Spatially autocorrelated noise fails this;
   genuine physics generalises across stretches of coast.

4  PHASE-RANDOMISED SURROGATES
   Generate fake divergence fields with the SAME spatial
   autocorrelation but no causal link, and see how often they
   beat the observed r. This gives a real p-value.

Run:
    cd /d "D:\\Shoeline Research"
    python test_longshore_rigorous.py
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

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

N_SURROGATE = 2000
N_BLOCKS    = 6
SEED        = 42
rng = np.random.default_rng(SEED)


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
banner("LOADING")

geo_path = os.path.join(OUT_DIR, "transect_geometry.csv")
if not os.path.exists(geo_path):
    sys.exit("ERROR: run test_longshore_physics.py first")

geo = pd.read_csv(geo_path)

comb = os.path.join(OUT_DIR, "ALL_transects_chainage_combined.csv")
cs = pd.read_csv(comb, parse_dates=["obs_date"])
cs["yr"] = (cs["obs_date"] - cs["obs_date"].min()).dt.days / 365.25

rows = []
for tid, g in cs.groupby("transect_id"):
    if len(g) < 50:
        continue
    sl = np.polyfit(g["yr"].values, g["chainage"].values, 1)[0]
    rows.append(dict(transect_id=tid, trend=sl))
tr = pd.DataFrame(rows)

m = geo.merge(tr, on="transect_id", how="inner").sort_values("num")
m = m.dropna(subset=["divergence", "trend", "alongshore_norm"]).reset_index(
    drop=True)

D = m["divergence"].values.astype(float)
T = m["trend"].values.astype(float)
P = m["alongshore_norm"].values.astype(float)

print(f"transects : {len(m)}")
print(f"trend     : {T.mean():+.3f} +/- {T.std():.3f} m/yr")
print(f"raw r(divergence, trend) : {np.corrcoef(D, T)[0,1]:+.4f}")
print(f"raw r(position,   trend) : {np.corrcoef(P, T)[0,1]:+.4f}")


# ==========================================================
banner("TEST 1  Partial correlation, controlling for position")


def resid(y, X):
    X = np.column_stack([np.ones(len(y))] + [x for x in X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_r(a, b, controls):
    ra = resid(a, controls)
    rb = resid(b, controls)
    return float(np.corrcoef(ra, rb)[0, 1])


print(f"{'controls':<34}{'partial r':>11}{'R2':>9}")
print("-" * 54)
for name, ctrl in [
    ("none (raw)",                     []),
    ("position",                       [P]),
    ("position + position^2",          [P, P ** 2]),
    ("position poly 3",                [P, P ** 2, P ** 3]),
    ("position poly 5",                [P, P ** 2, P ** 3, P ** 4, P ** 5]),
]:
    pr = partial_r(D, T, ctrl)
    print(f"{name:<34}{pr:>+11.4f}{pr**2:>9.4f}")

pr_main = partial_r(D, T, [P, P ** 2, P ** 3])


# ==========================================================
banner("TEST 2  Does divergence explain the DETRENDED residual?")

print(f"{'position model':<24}{'trend R2':>10}{'resid r':>10}{'resid R2':>10}")
print("-" * 54)
for deg in (1, 2, 3, 5, 8):
    co = np.polyfit(P, T, deg)
    fit = np.polyval(co, P)
    r2_pos = 1 - np.sum((T - fit) ** 2) / np.sum((T - T.mean()) ** 2)
    res = T - fit
    rr = float(np.corrcoef(D, res)[0, 1])
    print(f"{'poly degree '+str(deg):<24}{r2_pos:>10.4f}{rr:>+10.4f}"
          f"{rr**2:>10.4f}")

co = np.polyfit(P, T, 3)
T_res = T - np.polyval(co, P)
r_res = float(np.corrcoef(D, T_res)[0, 1])


# ==========================================================
banner("TEST 3  Spatial block cross-validation")

edges = np.linspace(0, len(m), N_BLOCKS + 1).astype(int)
scores_phys, scores_pos = [], []

for i in range(N_BLOCKS):
    te = np.zeros(len(m), bool)
    te[edges[i]:edges[i + 1]] = True
    trn = ~te
    if trn.sum() < 30 or te.sum() < 10:
        continue

    for feats, store in [([D], scores_phys), ([P, P ** 2, P ** 3], scores_pos)]:
        Xtr = np.column_stack([np.ones(trn.sum())] + [f[trn] for f in feats])
        Xte = np.column_stack([np.ones(te.sum())] + [f[te] for f in feats])
        beta, *_ = np.linalg.lstsq(Xtr, T[trn], rcond=None)
        pred = Xte @ beta
        ss_tot = np.sum((T[te] - T[trn].mean()) ** 2)
        store.append(1 - np.sum((T[te] - pred) ** 2) / ss_tot
                     if ss_tot > 0 else np.nan)

cv_phys = float(np.nanmean(scores_phys))
cv_pos  = float(np.nanmean(scores_pos))

print(f"blocks used : {len(scores_phys)}  ({len(m)//N_BLOCKS} transects each,"
      f" about {len(m)//N_BLOCKS*48.6/1000:.1f} km)")
print(f"\ndivergence only        out-of-block R2 : {cv_phys:+.4f}")
print(f"position polynomial    out-of-block R2 : {cv_pos:+.4f}")
print("\nper-block divergence R2 :",
      "  ".join(f"{s:+.3f}" for s in scores_phys))
print("\nNegative R2 means worse than predicting the training mean.")
print("A model driven by spatial smoothness alone typically fails here.")


# ==========================================================
banner("TEST 4  Phase-randomised surrogates")


def surrogate(x):
    """Same power spectrum, hence same autocorrelation, random phases."""
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0, 2 * np.pi, len(X))
    ph[0] = 0.0
    s = np.fft.irfft(np.abs(X) * np.exp(1j * ph), n=len(x))
    return s


r_obs = abs(float(np.corrcoef(D, T)[0, 1]))
r_obs_res = abs(r_res)

null_raw, null_res = [], []
for _ in range(N_SURROGATE):
    s = surrogate(D)
    null_raw.append(abs(np.corrcoef(s, T)[0, 1]))
    null_res.append(abs(np.corrcoef(s, T_res)[0, 1]))

null_raw = np.array(null_raw)
null_res = np.array(null_res)

p_raw = float((null_raw >= r_obs).mean())
p_res = float((null_res >= r_obs_res).mean())

print(f"surrogates : {N_SURROGATE}")
print(f"\nagainst the RAW trend")
print(f"   observed |r|      : {r_obs:.4f}")
print(f"   surrogate |r| mean: {null_raw.mean():.4f}   "
      f"p95 {np.percentile(null_raw,95):.4f}")
print(f"   p-value           : {p_raw:.4f}")
print(f"\nagainst the DETRENDED residual")
print(f"   observed |r|      : {r_obs_res:.4f}")
print(f"   surrogate |r| mean: {null_res.mean():.4f}   "
      f"p95 {np.percentile(null_res,95):.4f}")
print(f"   p-value           : {p_res:.4f}")


# ==========================================================
banner("VERDICT")

crit = {
    "partial r (poly3) > 0.2":   abs(pr_main) > 0.2,
    "residual r > 0.2":          abs(r_res) > 0.2,
    "block CV R2 > 0":           cv_phys > 0,
    "surrogate p < 0.05":        p_res < 0.05,
}
for k, v in crit.items():
    print(f"   {'PASS' if v else 'FAIL'}   {k}")

n_pass = sum(crit.values())
print(f"\npassed {n_pass} of 4")

if n_pass >= 3:
    verdict = "GO"
    msg = ["Longshore divergence carries real signal beyond spatial",
           "smoothness. Build the constraint, and add the local shore",
           "normal as a per-transect feature."]
elif n_pass == 2:
    verdict = "WEAK GO"
    msg = ["Partly real, partly spatial confounding. Add the local",
           "shore normal and Qs as FEATURES -- that needs no causal",
           "claim and cannot hurt. Keep the hard constraint weak",
           "(lambda 0.05-0.1) and report the diagnostics honestly."]
else:
    verdict = "NO-GO"
    msg = ["The apparent correlation was spatial autocorrelation.",
           "Both divergence and the erosion trend are smooth along",
           "the coast, so they correlate without a causal link.",
           "",
           "The likely real driver is the Colorado River outlet: a",
           "sediment source at one end produces a monotonic supply",
           "gradient, which is exactly what the position control",
           "picked up (r = +0.589).",
           "",
           "Do NOT claim longshore physics. Instead:",
           "  - add local shore normal / Qs as features (free, honest)",
           "  - re-download ERA5 daily to restore the Hs range",
           "  - report the physics tests as negative results with",
           "    diagnosed causes -- two failed constraints, both",
           "    explained, is a genuine methodological contribution"]

print(f"\n>>> {verdict}\n")
for line in msg:
    print("   " + line)

with open(os.path.join(OUT_DIR, "longshore_rigorous_verdict.json"), "w") as f:
    json.dump({
        "verdict": verdict, "n_pass": n_pass,
        "r_raw": float(np.corrcoef(D, T)[0, 1]),
        "r_position_control": float(np.corrcoef(P, T)[0, 1]),
        "partial_r_poly3": pr_main,
        "residual_r": r_res,
        "cv_r2_divergence": cv_phys,
        "cv_r2_position": cv_pos,
        "p_surrogate_raw": p_raw,
        "p_surrogate_residual": p_res,
    }, f, indent=2)

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
km = m["alongshore_m"].values / 1000

ax[0, 0].plot(km, T, color="#2E7D6F", label="observed trend")
ax[0, 0].plot(km, np.polyval(co, P), "--", color="#B8860B",
              label="position poly3")
ax[0, 0].set_xlabel("alongshore (km)")
ax[0, 0].set_ylabel("trend (m/yr)")
ax[0, 0].legend()
ax[0, 0].grid(alpha=.3)

ax[0, 1].scatter(D, T_res, s=8, alpha=.5, color="#7F77DD")
ax[0, 1].set_xlabel("divergence")
ax[0, 1].set_ylabel("detrended trend")
ax[0, 1].set_title(f"residual r = {r_res:+.3f}")
ax[0, 1].grid(alpha=.3)

ax[1, 0].hist(null_res, bins=50, color="#bbb", label="surrogates")
ax[1, 0].axvline(r_obs_res, color="#c00", lw=2, label="observed")
ax[1, 0].set_xlabel("|r| against detrended trend")
ax[1, 0].set_title(f"p = {p_res:.4f}")
ax[1, 0].legend()

ax[1, 1].bar(["divergence", "position"], [cv_phys, cv_pos],
             color=["#2E7D6F", "#999"])
ax[1, 1].axhline(0, color="#c00", ls=":")
ax[1, 1].set_ylabel("out-of-block R2")
ax[1, 1].set_title("spatial block CV")
ax[1, 1].grid(alpha=.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "longshore_rigorous.png"), dpi=130)

print("\nsaved: longshore_rigorous_verdict.json")
print("saved: longshore_rigorous.png")
banner("DONE")