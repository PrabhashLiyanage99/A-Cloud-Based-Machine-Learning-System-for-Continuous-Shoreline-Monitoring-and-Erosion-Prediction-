"""
calibrate_dean_v7.py
===========================================================
FIXES A DATA-SOURCE BUG IN calibrate_dean_v6.py

The v6 calibration script read wave energy from the MONTHLY
master file. Running it after the daily rebuild produced:

    E range : 0.314 .. 0.916 m^2
    energy blocks : 168

Those are the monthly numbers. The whole point of downloading
daily ERA5 was to restore the dynamic range:

    monthly Hs   0.45 - 1.04 m   ->  E  0.20 - 1.08
    daily   Hs   0.16 - 3.04 m   ->  E  0.03 - 9.24

So the "WEAK GO" verdict from that run is not valid -- it was
computed on the same compressed data that produced the original
NO-GO. This script reads the daily file instead.

WHAT IS TESTED
--------------
    dS/dt   = C * sqrt(E) * (Eeq(S) - E)
    Eeq(S)  = a*S + b

1  per-transect equilibrium fit on the TRAIN split only.
   'a' must be NEGATIVE for the feedback to be stable:
   beach accretes -> S grows -> Eeq falls -> accretion stops.

2  fit C by least squares and report the R2. That number is
   how much observed change the physics explains alone.

TWO ENERGY DEFINITIONS ARE TESTED
---------------------------------
   E_mean  block-mean of daily Hs^2      (average forcing)
   E_max   block-max  of daily Hs_max^2  (storm peak)

Dean-type equilibrium responds to storm forcing, which is
exactly what monthly averaging destroyed. If the physics only
works with E_max, that is itself the finding.

Run:
    cd /d "D:\\Shoeline Research"
    python calibrate_dean_v7.py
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

TAG           = "v7_3mo"
SEASON_MONTHS = 3
MIN_PAIRS     = 20
R2_EQ_MIN     = 0.02
STORM_THRESH  = 2.0


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


def block_index_int(dt, months):
    return ((dt.dt.year * 12 + (dt.dt.month - 1)) // months).astype(np.int64)


# ==========================================================
banner("LOADING")

meta_path = os.path.join(OUT_DIR, f"sequence_metadata_{TAG}.csv")
if not os.path.exists(meta_path):
    sys.exit(f"ERROR: {meta_path} not found. Run combine_and_prepare_v7.py first.")

meta = pd.read_csv(meta_path, parse_dates=["block"])
print(f"metadata rows : {len(meta):,}")
print(f"transects     : {meta['transect_id'].nunique()}")
print(f"splits        : {meta['split'].value_counts().to_dict()}")

daily_path = os.path.join(OUT_DIR, "ALL_transects_era5_DAILY_combined.csv")
if not os.path.exists(daily_path):
    sys.exit(f"ERROR: {daily_path} not found.\n"
             f"Run verify_and_map_daily_era5.py first.")

era = pd.read_csv(daily_path)
era["date"] = pd.to_datetime(era["date"], errors="coerce")
era = era.dropna(subset=["date", "Hs_mean", "Hs_max"])

# collapse to unique grid series, then aggregate to blocks
era["grid"] = (era["lat_grid"].round(2).astype(str) + "_"
               + era["lon_grid"].round(2).astype(str))
era["bidx"] = block_index_int(era["date"], SEASON_MONTHS)

gmap = era.groupby("transect_id")["grid"].first().rename("grid").reset_index()
daily = era.drop_duplicates(subset=["grid", "date"])[
    ["grid", "bidx", "Hs_mean", "Hs_max"]].copy()

print(f"\ndaily records : {len(daily):,}")
print(f"grid series   : {daily['grid'].nunique()}")
print(f"Hs_mean range : {daily['Hs_mean'].min():.2f} .. "
      f"{daily['Hs_mean'].max():.2f} m")
print(f"Hs_max  range : {daily['Hs_max'].min():.2f} .. "
      f"{daily['Hs_max'].max():.2f} m")

daily["E"] = daily["Hs_mean"] ** 2
daily["E_pk"] = daily["Hs_max"] ** 2

Eblk = daily.groupby(["grid", "bidx"]).agg(
    E_mean=("E", "mean"),
    E_max=("E_pk", "max"),
    n_days=("E", "size"),
).reset_index()

print(f"\nenergy blocks : {len(Eblk):,}")
print(f"days per block: {Eblk['n_days'].mean():.1f}")
print(f"E_mean range  : {Eblk['E_mean'].min():.3f} .. "
      f"{Eblk['E_mean'].max():.3f} m^2")
print(f"E_max  range  : {Eblk['E_max'].min():.3f} .. "
      f"{Eblk['E_max'].max():.3f} m^2")

print("\nCOMPARE to the v6 run, which reported E 0.314 .. 0.916.")
if Eblk["E_max"].max() < 1.5:
    print("WARNING: range still compressed -- check the daily file")
else:
    print("OK: dynamic range restored")

# attach energy to each metadata row
meta["bidx"] = block_index_int(meta["block"], SEASON_MONTHS)
meta = meta.merge(gmap, on="transect_id", how="left")
meta = meta.merge(Eblk[["grid", "bidx", "E_mean", "E_max"]],
                  on=["grid", "bidx"], how="left")
meta = meta.dropna(subset=["E_mean", "E_max"])

meta["dt_years"] = meta["gap_months"] / 12.0
meta["dS_obs"]   = meta["S_true"] - meta["S_prev"]

print(f"\nrows with energy : {len(meta):,}")


# ==========================================================
def run_variant(E_COL):
    """Calibrate and score the physics using one energy definition."""
    banner(f"VARIANT  E = {E_COL}")

    train = meta[meta["split"] == "train"].copy()
    rows = []

    for tid, g in train.groupby("transect_id"):
        if len(g) < MIN_PAIRS:
            rows.append(dict(transect_id=tid, a=np.nan, b=np.nan,
                             r2=np.nan, n=len(g), reason="too few pairs"))
            continue
        S = g["S_prev"].values
        E = g[E_COL].values
        if S.std() < 1e-6 or E.std() < 1e-9:
            rows.append(dict(transect_id=tid, a=np.nan, b=np.nan,
                             r2=np.nan, n=len(g), reason="no variance"))
            continue

        a, b = np.polyfit(S, E, 1)
        pred = a * S + b
        ss_tot = np.sum((E - E.mean()) ** 2)
        r2 = 1 - np.sum((E - pred) ** 2) / ss_tot if ss_tot > 0 else np.nan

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

    print(f"transects            : {len(cal)}")
    print(f"  a negative (stable): {(cal['a'] < 0).sum()}")
    print(f"  passed all checks  : {cal['physics_ok'].sum()}"
          f"  ({100*cal['physics_ok'].mean():.1f}%)")
    for r, n in cal["reason"].value_counts().items():
        print(f"   {r:<24} {n}")

    ok = cal[cal["physics_ok"] == 1]
    if len(ok):
        print(f"\n  a  median {ok['a'].median():.6f}")
        print(f"  b  median {ok['b'].median():.4f}")
        print(f"  R2 median {ok['r2'].median():.4f}")

        # how much of E does S actually control?
        Srange = train["S_prev"].quantile([0.05, 0.95]).values
        eeq_span = abs(ok["a"].median() * (Srange[1] - Srange[0]))
        e_span = train[E_COL].quantile(0.95) - train[E_COL].quantile(0.05)
        print(f"\n  Eeq span over the S range : {eeq_span:.4f} m^2")
        print(f"  E   span over time        : {e_span:.4f} m^2")
        print(f"  ratio Eeq/E               : {eeq_span/max(e_span,1e-9):.3f}")
        print("  If this ratio is far below 1, S barely influences")
        print("  (Eeq - E) and the equation collapses to 'waves erode'.")

    # ---- fit C ----
    m = train.merge(cal[["transect_id", "a", "b", "physics_ok"]],
                    on="transect_id", how="left")
    m = m[m["physics_ok"] == 1].dropna(subset=["a", "b"])

    if len(m) < 100:
        print(f"\nonly {len(m)} usable samples -- cannot fit C reliably")
        return dict(E_col=E_COL, C=np.nan, r2=np.nan,
                    n_ok=int(cal["physics_ok"].sum()), cal=cal)

    Eeq = m["a"].values * m["S_prev"].values + m["b"].values
    Ev = m[E_COL].values
    x = np.sqrt(np.maximum(Ev, 1e-9)) * (Eeq - Ev) * m["dt_years"].values
    dS = m["dS_obs"].values

    C = float(np.sum(x * dS) / np.sum(x * x))
    pred = C * x
    ss_tot = np.sum((dS - dS.mean()) ** 2)
    r2 = float(1 - np.sum((dS - pred) ** 2) / ss_tot)
    corr = float(np.corrcoef(x, dS)[0, 1])

    print(f"\nsamples used      : {len(m):,}")
    print(f"C fitted          : {C:.6f}")
    print(f"correlation(x,dS) : {corr:+.4f}")
    print(f"R2 of physics     : {r2:+.4f}")
    print(f"physics-only MAE  : {np.mean(np.abs(dS - pred)):.2f} m")
    print(f"persistence MAE   : {np.mean(np.abs(dS)):.2f} m")

    return dict(E_col=E_COL, C=C, r2=r2,
                n_ok=int(cal["physics_ok"].sum()), cal=cal)


res_mean = run_variant("E_mean")
res_max  = run_variant("E_max")


# ==========================================================
banner("COMPARISON")

print(f"{'energy':<12}{'transects ok':>14}{'C':>14}{'R2':>10}")
print("-" * 50)
for r in (res_mean, res_max):
    c = "n/a" if not np.isfinite(r["C"]) else f"{r['C']:.4f}"
    q = "n/a" if not np.isfinite(r["r2"]) else f"{r['r2']:+.4f}"
    print(f"{r['E_col']:<12}{r['n_ok']:>14}{c:>14}{q:>10}")

best = max([r for r in (res_mean, res_max) if np.isfinite(r["r2"])],
           key=lambda r: r["r2"], default=None)


# ==========================================================
banner("VERDICT")

if best is None:
    verdict, r2b = "NO-GO", float("nan")
    msg = ["Neither energy definition produced a usable calibration.",
           "Too few transects have a stable equilibrium fit."]
else:
    r2b = best["r2"]
    if r2b > 0.10:
        verdict = "GO"
        msg = [f"Physics carries real signal using E = {best['E_col']}.",
               f"Use C = {best['C']:.6f} and sweep lambda 0.1 / 0.3 / 0.5.",
               "Compare against the pure data-driven v7 result."]
    elif r2b > 0.02:
        verdict = "WEAK GO"
        msg = [f"Weak but non-zero using E = {best['E_col']}.",
               f"Use C = {best['C']:.6f} with a SMALL lambda: 0.05 / 0.1.",
               "Do not expect an accuracy gain on Matagorda. The honest",
               "framing is a soft prior whose value is tested on",
               "transfer to Kalido, not on raw accuracy here."]
    else:
        verdict = "NO-GO"
        msg = ["Physics still explains almost nothing, even with the",
               "daily storm range restored.",
               "",
               "That is a stronger result than the first NO-GO, because",
               "the obvious explanation has been eliminated: it is not",
               "the compressed wave range. Report it as such."]

print(f">>> {verdict}"
      + (f"   (best R2 = {r2b:+.4f})" if np.isfinite(r2b) else "") + "\n")
for line in msg:
    print("   " + line)

if best is not None:
    best["cal"].to_csv(
        os.path.join(OUT_DIR, f"dean_calibration_{TAG}.csv"), index=False)

with open(os.path.join(OUT_DIR, f"dean_verdict_{TAG}.json"), "w") as f:
    json.dump({
        "tag": TAG,
        "season_months": SEASON_MONTHS,
        "source": "daily ERA5",
        "E_mean_R2": None if not np.isfinite(res_mean["r2"]) else res_mean["r2"],
        "E_max_R2":  None if not np.isfinite(res_max["r2"])  else res_max["r2"],
        "best_energy": None if best is None else best["E_col"],
        "C_fitted": None if best is None or not np.isfinite(best["C"])
                    else best["C"],
        "r2_physics": None if not np.isfinite(r2b) else r2b,
        "verdict": verdict,
    }, f, indent=2)

print(f"\nsaved: dean_calibration_{TAG}.csv")
print(f"saved: dean_verdict_{TAG}.json")
banner("DONE")