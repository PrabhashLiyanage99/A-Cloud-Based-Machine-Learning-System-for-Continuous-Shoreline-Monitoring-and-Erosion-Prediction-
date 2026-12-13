"""
calibrate_dean_v6.py
===========================================================
GO / NO-GO TEST FOR THE PHYSICS CONSTRAINT

Before spending days tuning lambda, this script answers one
question: does the Miller-Dean / Yates equilibrium equation
actually describe YOUR beach?

    dS/dt = C * sqrt(E) * (Eeq(S) - E)
    Eeq(S) = a*S + b          E = Hs^2

Two things get checked.

1  PER-TRANSECT EQUILIBRIUM FIT
   Regress E on S using the training split only.
   For the feedback to be STABLE, 'a' must be NEGATIVE:

       beach accretes -> S grows -> Eeq falls -> eventually
       Eeq < E -> accretion stops.        stable, a < 0

       if a > 0 the loop runs away and the equation is
       physically meaningless for that transect.

2  GLOBAL RATE COEFFICIENT C  (this is the real test)
   With a and b known, fit C by least squares:

       x        = sqrt(E) * (Eeq(S_prev) - E) * dt
       dS_obs   = S_true - S_prev
       C        = sum(x * dS_obs) / sum(x^2)

   The R2 of that fit is how much of the observed shoreline
   change the physics explains on its own. That number decides
   whether the constraint can help.

       R2 > 0.10   physics carries real signal -> train PI-LSTM
       R2 0.02-0.10 weak but usable as a regulariser
       R2 < 0.02   physics does not describe this beach

NOTE: C is FITTED here, not guessed. The old scripts hardcoded
C_RATE = 0.05, which has no physical basis -- C carries units
of m^-2 yr^-1 and must come from the data.

Run:
    cd /d "D:\\Shoeline Research"
    python calibrate_dean_v6.py
===========================================================
"""

import os
import sys
import json
import glob

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

TAG           = "v6_3mo"      # the run that produced skill +0.240
SEASON_MONTHS = 3
MIN_PAIRS     = 20            # transect needs this many train pairs
R2_EQ_MIN     = 0.02          # equilibrium fit quality floor


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ----------------------------------------------------------
banner("LOADING")

meta_path = os.path.join(OUT_DIR, f"sequence_metadata_{TAG}.csv")
if not os.path.exists(meta_path):
    sys.exit(f"ERROR: {meta_path} not found. Run combine_and_prepare_v6.py first.")

meta = pd.read_csv(meta_path, parse_dates=["block"])
print(f"metadata rows : {len(meta):,}")
print(f"transects     : {meta['transect_id'].nunique()}")
print(f"splits        : {meta['split'].value_counts().to_dict()}")

# ERA5 -> block energy
era_hits = [p for p in glob.glob(os.path.join(PROJECT_DIR, "**",
            "ALL_transects_era5_combined_FINAL.csv"), recursive=True)
            if "venv" not in p.lower()]
if not era_hits:
    sys.exit("ERROR: ERA5 master csv not found")

era = pd.read_csv(era_hits[0])
era["dates"] = pd.to_datetime(era["dates"], errors="coerce")
era = era.dropna(subset=["dates", "Hs"])

# waves are identical across transects -> one series
wav = era.groupby("dates")["Hs"].mean().reset_index()
wav["E"] = wav["Hs"] ** 2
mn = wav["dates"].dt.year * 12 + (wav["dates"].dt.month - 1)
wav["bidx"] = mn // SEASON_MONTHS

Eblk = wav.groupby("bidx")["E"].mean()
print(f"energy blocks : {len(Eblk)}")

# attach E to each metadata row via its block
mn2 = meta["block"].dt.year * 12 + (meta["block"].dt.month - 1)
meta["bidx"] = mn2 // SEASON_MONTHS
meta["E"] = meta["bidx"].map(Eblk)
meta["E_prev"] = meta["bidx"].sub(1).map(Eblk)
meta = meta.dropna(subset=["E", "E_prev"])

meta["dt_years"] = meta["gap_months"] / 12.0
meta["dS_obs"]   = meta["S_true"] - meta["S_prev"]

print(f"rows with energy : {len(meta):,}")
print(f"E range          : {meta['E'].min():.3f} .. {meta['E'].max():.3f} m^2")


# ----------------------------------------------------------
banner("PART 1  Per-transect equilibrium fit  Eeq(S) = a*S + b")

train = meta[meta["split"] == "train"]
rows = []

for tid, g in train.groupby("transect_id"):
    if len(g) < MIN_PAIRS:
        rows.append(dict(transect_id=tid, a=np.nan, b=np.nan,
                         r2=np.nan, n=len(g), reason="too few pairs"))
        continue

    S = g["S_prev"].values
    E = g["E"].values
    if S.std() < 1e-6:
        rows.append(dict(transect_id=tid, a=np.nan, b=np.nan,
                         r2=np.nan, n=len(g), reason="no S variance"))
        continue

    a, b = np.polyfit(S, E, 1)
    pred = a * S + b
    ss_res = np.sum((E - pred) ** 2)
    ss_tot = np.sum((E - E.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    if a >= 0:
        reason = "a positive - unstable"
    elif not np.isfinite(r2) or r2 < R2_EQ_MIN:
        reason = "weak fit"
    else:
        reason = "ok"

    rows.append(dict(transect_id=tid, a=a, b=b, r2=r2,
                     n=len(g), reason=reason))

cal = pd.DataFrame(rows)
cal["physics_ok"] = (cal["reason"] == "ok").astype(int)

n_tot = len(cal)
print(f"transects            : {n_tot}")
print(f"  a negative (stable): {(cal['a'] < 0).sum()}")
print(f"  a positive (bad)   : {(cal['a'] >= 0).sum()}")
print(f"  passed all checks  : {cal['physics_ok'].sum()}"
      f"  ({100*cal['physics_ok'].mean():.1f}%)")

print("\nreason breakdown:")
for r, n in cal["reason"].value_counts().items():
    print(f"   {r:<24} {n}")

ok = cal[cal["physics_ok"] == 1]
if len(ok):
    print(f"\nfor passing transects:")
    print(f"   a  median {ok['a'].median():.6f}   "
          f"range {ok['a'].min():.6f} .. {ok['a'].max():.6f}")
    print(f"   b  median {ok['b'].median():.4f}")
    print(f"   R2 median {ok['r2'].median():.4f}   "
          f"max {ok['r2'].max():.4f}")

cal.to_csv(os.path.join(OUT_DIR, f"dean_calibration_{TAG}.csv"), index=False)


# ----------------------------------------------------------
banner("PART 2  Fitting the rate coefficient C   (THE REAL TEST)")

m = train.merge(cal[["transect_id", "a", "b", "physics_ok"]],
                on="transect_id", how="left")
m = m[m["physics_ok"] == 1].dropna(subset=["a", "b"])

if len(m) < 100:
    print("Not enough usable transects to fit C.")
    print(">>> NO-GO: the equilibrium assumption fails on this beach.")
    C_FIT, r2_phys = np.nan, np.nan
else:
    Eeq = m["a"].values * m["S_prev"].values + m["b"].values
    x = np.sqrt(np.maximum(m["E"].values, 1e-9)) * (Eeq - m["E"].values) \
        * m["dt_years"].values
    dS = m["dS_obs"].values

    C_FIT = float(np.sum(x * dS) / np.sum(x * x))
    pred = C_FIT * x
    ss_res = np.sum((dS - pred) ** 2)
    ss_tot = np.sum((dS - dS.mean()) ** 2)
    r2_phys = float(1 - ss_res / ss_tot)
    corr = float(np.corrcoef(x, dS)[0, 1])

    print(f"samples used      : {len(m):,}")
    print(f"C fitted          : {C_FIT:.6f}   (m^-2 yr^-1)")
    print(f"correlation(x,dS) : {corr:+.4f}")
    print(f"R2 of physics     : {r2_phys:+.4f}")
    print(f"physics-only MAE  : {np.mean(np.abs(dS - pred)):.2f} m")
    print(f"persistence MAE   : {np.mean(np.abs(dS)):.2f} m")


# ----------------------------------------------------------
banner("VERDICT")

if not np.isfinite(r2_phys):
    verdict = "NO-GO"
    msg = ["The equilibrium equation does not fit this beach.",
           "Matagorda is likely longshore-transport dominated, not",
           "cross-shore equilibrium dominated -- there is a river",
           "outlet nearby and your CERC Qs feature already helps.",
           "",
           "Report this as a finding, and consider constraining on",
           "longshore sediment continuity instead of Dean equilibrium."]
elif r2_phys > 0.10:
    verdict = "GO"
    msg = ["Physics carries real signal. Train the PI-LSTM.",
           f"Use C = {C_FIT:.6f} and sweep lambda over 0.1 / 0.3 / 0.5 / 1.0.",
           "Beat the baseline skill of +0.240."]
elif r2_phys > 0.02:
    verdict = "WEAK GO"
    msg = ["Physics is weak but usable as a regulariser.",
           f"Use C = {C_FIT:.6f} and keep lambda SMALL: 0.05 / 0.1 / 0.2.",
           "A large lambda will drag the model away from the data and",
           "your skill will drop below +0.240.",
           "Expect a modest gain, or a gain in generalisation rather",
           "than in raw accuracy -- test that on Kalido later."]
else:
    verdict = "NO-GO"
    msg = ["Physics explains almost nothing here.",
           "Do NOT expect PI-LSTM to raise accuracy on this site.",
           "",
           "This is still a publishable result: you tested the",
           "equilibrium assumption quantitatively and it failed on a",
           "longshore-dominated beach. That justifies switching the",
           "physics constraint, not abandoning the method."]

print(f">>> {verdict}\n")
for line in msg:
    print("   " + line)

with open(os.path.join(OUT_DIR, f"dean_verdict_{TAG}.json"), "w") as f:
    json.dump({
        "tag": TAG,
        "season_months": SEASON_MONTHS,
        "transects_total": int(n_tot),
        "transects_passing": int(cal["physics_ok"].sum()),
        "a_negative_count": int((cal["a"] < 0).sum()),
        "C_fitted": None if not np.isfinite(C_FIT) else C_FIT,
        "r2_physics": None if not np.isfinite(r2_phys) else r2_phys,
        "verdict": verdict,
    }, f, indent=2)

print(f"\nsaved: dean_calibration_{TAG}.csv")
print(f"saved: dean_verdict_{TAG}.json")
banner("DONE")