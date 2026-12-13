"""
test_longshore_physics.py
===========================================================
Dean equilibrium was rejected (R2 = 0.0027). This tests the
alternative, which is the physics ShorelineS itself uses.

WHY DEAN FAILED
---------------
    Eeq(S) = 0.6877 - 0.000709*S
    Eeq varies by ~0.07 m2 across the beach
    E    varies by ~0.60 m2 over time

The S-dependence is 9x too weak, so (Eeq - E) is governed
entirely by E and the equation collapses to "waves always
erode". No restoring force, no accretion, no skill.

Root cause: monthly averaging compressed Hs to 0.56-0.96 m.
Equilibrium models need the storm/calm alternation that the
averaging destroyed.

THE ALTERNATIVE: LONGSHORE SEDIMENT CONTINUITY
----------------------------------------------
    dS/dt = -(1/d_c) * dQs/dx

Sand piles up where longshore transport CONVERGES and is lost
where it DIVERGES. Qs from the CERC formula:

    Qs = K * Hs^2.5 * sin(2*theta)
    theta = wave angle relative to the LOCAL shore normal

CRITICAL POINT
--------------
Every previous script used ONE shore orientation (25.8 deg) for
all 393 transects. With waves also identical across transects,
Qs was a single number, so dQs/dx was exactly ZERO everywhere
and longshore physics was invisible by construction.

The shoreline actually curves 34.5 deg from end to end, with
spatial coherence 0.99 and neighbour-to-neighbour jumps of only
0.14 deg -- real geometry, not coordinate noise. Using the LOCAL
orientation makes Qs vary per transect and dQs/dx non-zero.

THE TEST
--------
Compute each transect's observed long-term trend (m/yr) and
correlate it against the mean transport divergence. If the
divergence pattern explains where the beach erodes, longshore
continuity is the right constraint for this site.

    |r| > 0.4   strong -> build the longshore-constrained PI-LSTM
    |r| 0.2-0.4 usable
    |r| < 0.2   this beach is not simply longshore-driven either

Run:
    cd /d "D:\\Shoeline Research"
    python test_longshore_physics.py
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

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR     = os.path.join(PROJECT_DIR, "output")

SMOOTH_W      = 10       # +/- transects for local orientation
SEASON_MONTHS = 3
UTM_EPSG      = "EPSG:32614"


def banner(t):
    print("\n" + "=" * 62)
    print(t)
    print("=" * 62)


# ==========================================================
banner("LOADING")

comb = os.path.join(OUT_DIR, "ALL_transects_chainage_combined.csv")
if not os.path.exists(comb):
    sys.exit(f"ERROR: {comb} not found. Run combine_and_prepare_v6.py first.")

cs = pd.read_csv(comb, parse_dates=["obs_date"])
print(f"chainage observations : {len(cs):,}")
print(f"transects             : {cs['transect_id'].nunique()}")

era_hits = [p for p in glob.glob(os.path.join(PROJECT_DIR, "**",
            "ALL_transects_era5_combined_FINAL.csv"), recursive=True)
            if "venv" not in p.lower()]
if not era_hits:
    sys.exit("ERROR: ERA5 master csv not found")

era = pd.read_csv(era_hits[0])
era["dates"] = pd.to_datetime(era["dates"], errors="coerce")
era = era.dropna(subset=["dates", "Hs", "Dir"])


# ==========================================================
banner("STEP 1  Local shore orientation per transect")

t = era.groupby("transect_id")[["shoreline_cross_lat",
                                "shoreline_cross_lon"]].first().reset_index()
t["num"] = t["transect_id"].str.extract(r"(\d+)$").astype(int)
t = t.sort_values("num").reset_index(drop=True)

try:
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", UTM_EPSG, always_xy=True)
    xs, ys = tf.transform(t["shoreline_cross_lon"].values,
                          t["shoreline_cross_lat"].values)
except ImportError:
    lat0 = np.radians(t["shoreline_cross_lat"].mean())
    xs = t["shoreline_cross_lon"].values * 111320.0 * np.cos(lat0)
    ys = t["shoreline_cross_lat"].values * 110540.0

# doubled-angle smoothing: correct for an orientation defined mod 180
ang = np.arctan2(np.gradient(ys), np.gradient(xs))
k = np.ones(2 * SMOOTH_W + 1) / (2 * SMOOTH_W + 1)
sm_s = np.convolve(np.sin(2 * ang), k, mode="same")
sm_c = np.convolve(np.cos(2 * ang), k, mode="same")
coherence = np.hypot(sm_s, sm_c)
az_local = np.degrees(np.unwrap(0.5 * np.arctan2(sm_s, sm_c)))

# alongshore distance
dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])

t["x_utm"] = xs
t["y_utm"] = ys
t["alongshore_m"] = dist
t["alongshore_norm"] = dist / dist.max()
t["shore_azimuth"] = az_local
t["shore_normal"] = az_local - 90.0
t["coherence"] = coherence

jump = np.abs(np.diff(az_local))
print(f"azimuth mean / std : {az_local.mean():.2f} / {az_local.std():.2f} deg")
print(f"total swing        : {az_local.max()-az_local.min():.2f} deg")
print(f"coherence          : {coherence.mean():.4f}  (1.0 = real geometry)")
print(f"neighbour jump     : {jump.mean():.3f} deg mean")

if coherence.mean() < 0.8:
    print("WARNING: low coherence, orientation may be noise-dominated")
else:
    print("OK: orientation is smooth real curvature, not noise")


# ==========================================================
banner("STEP 2  Observed long-term trend per transect")

cs["yr"] = (cs["obs_date"] - cs["obs_date"].min()).dt.days / 365.25
rows = []
for tid, g in cs.groupby("transect_id"):
    if len(g) < 50:
        continue
    sl, ic = np.polyfit(g["yr"].values, g["chainage"].values, 1)
    pred = sl * g["yr"].values + ic
    ss_tot = np.sum((g["chainage"].values - g["chainage"].mean()) ** 2)
    r2 = 1 - np.sum((g["chainage"].values - pred) ** 2) / ss_tot \
        if ss_tot > 0 else np.nan
    rows.append(dict(transect_id=tid, trend_m_per_yr=sl,
                     trend_r2=r2, n_obs=len(g),
                     mean_chainage=g["chainage"].mean()))

tr = pd.DataFrame(rows)
print(f"transects with trend : {len(tr)}")
print(f"trend mean / std     : {tr['trend_m_per_yr'].mean():+.3f} / "
      f"{tr['trend_m_per_yr'].std():.3f} m/yr")
print(f"trend range          : {tr['trend_m_per_yr'].min():+.2f} .. "
      f"{tr['trend_m_per_yr'].max():+.2f} m/yr")
print(f"eroding transects    : {(tr['trend_m_per_yr'] < 0).sum()} / {len(tr)}")


# ==========================================================
banner("STEP 3  Longshore transport and its divergence")

wav = era.groupby("dates")[["Hs", "Dir"]].mean().reset_index()
print(f"wave records : {len(wav)}")
print(f"Hs  {wav['Hs'].min():.3f} .. {wav['Hs'].max():.3f} m")
print(f"Dir {wav['Dir'].min():.1f} .. {wav['Dir'].max():.1f} deg")

g = t.sort_values("num").reset_index(drop=True)
normal = g["shore_normal"].values

# Qs per (transect, time), averaged over time
Qs_sum = np.zeros(len(g))
for _, w in wav.iterrows():
    th = ((w["Dir"] - normal + 180.0) % 360.0) - 180.0
    Qs_sum += (w["Hs"] ** 2.5) * np.sin(2 * np.radians(th))
Qs_mean = Qs_sum / len(wav)

# divergence along the shore. negative dQs/dx = convergence = accretion
dx = np.gradient(g["alongshore_m"].values)
dQs_dx = np.gradient(Qs_mean) / np.where(dx == 0, np.nan, dx)
divergence = -dQs_dx

g["Qs_mean"] = Qs_mean
g["dQs_dx"] = dQs_dx
g["divergence"] = divergence

print(f"\nQs_mean    : {Qs_mean.min():+.4f} .. {Qs_mean.max():+.4f} "
      f"(std {Qs_mean.std():.4f})")
print(f"unique Qs  : {len(np.unique(np.round(Qs_mean, 8)))} "
      f"of {len(g)}  <-- was 1 with a single global orientation")
print(f"divergence : std {np.nanstd(divergence):.3e}")


# ==========================================================
banner("STEP 4  THE TEST  -- does divergence explain the trend?")

m = g.merge(tr, on="transect_id", how="inner").dropna(
    subset=["divergence", "trend_m_per_yr"])
print(f"transects compared : {len(m)}")

if len(m) < 50:
    sys.exit("ERROR: too few matched transects")


def report(name, a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return np.nan
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    print(f"   {name:<42} r = {r:+.4f}   R2 = {r**2:.4f}")
    return r


print("\ncorrelation with observed trend (m/yr):")
r_div = report("longshore divergence  -dQs/dx", m["divergence"].values,
               m["trend_m_per_yr"].values)
r_qs = report("Qs_mean (transport magnitude)", m["Qs_mean"].values,
              m["trend_m_per_yr"].values)
r_az = report("local shore azimuth", m["shore_azimuth"].values,
              m["trend_m_per_yr"].values)
r_as = report("alongshore position (control)", m["alongshore_norm"].values,
              m["trend_m_per_yr"].values)

# smoothed divergence -- gradients are noisy at 48 m spacing
for w in (5, 15, 30):
    sm = pd.Series(m["divergence"].values).rolling(
        2 * w + 1, center=True, min_periods=w).mean().values
    report(f"divergence smoothed +/-{w}", sm, m["trend_m_per_yr"].values)

best = max([abs(x) for x in [r_div, r_qs, r_az] if np.isfinite(x)] or [0])


# ==========================================================
banner("VERDICT")

if best > 0.4:
    verdict = "GO"
    msg = ["Longshore transport explains the alongshore erosion",
           "pattern. Build the PI-LSTM with a continuity constraint:",
           "",
           "    dS/dt = -(1/d_c) * dQs/dx",
           "",
           "and add the per-transect local shore angle as a feature.",
           "That also fixes the identical-input problem, because Qs",
           "now differs between transects."]
elif best > 0.2:
    verdict = "WEAK GO"
    msg = ["A usable relationship, mixed with other processes",
           "(the Colorado River outlet is the obvious candidate).",
           "Worth adding the local shore angle as a FEATURE even if",
           "the hard physics constraint stays weak.",
           "Try the constraint with a small lambda: 0.05 - 0.2."]
else:
    verdict = "NO-GO"
    msg = ["Neither Dean equilibrium nor simple longshore continuity",
           "explains this beach with monthly-averaged waves.",
           "",
           "The honest conclusion is about the DATA, not the method:",
           "monthly ERA5 cannot resolve the storm events that drive",
           "shoreline change. Two ways forward:",
           "",
           "  1  re-download ERA5 at DAILY resolution (free, CDS API)",
           "     and rebuild. That restores the Hs dynamic range both",
           "     physics constraints need.",
           "  2  keep the pure-LSTM result (skill +0.240) as the",
           "     contribution and reframe the physics component as a",
           "     TRANSFER mechanism tested on Kalido, not as an",
           "     accuracy improvement on Matagorda.",
           "",
           "Add the local shore angle as a feature regardless -- it is",
           "free per-transect information you are currently discarding."]

print(f">>> {verdict}   (best |r| = {best:.4f})\n")
for line in msg:
    print("   " + line)

g[["transect_id", "num", "alongshore_m", "alongshore_norm",
   "shore_azimuth", "shore_normal", "coherence",
   "Qs_mean", "dQs_dx", "divergence"]].to_csv(
    os.path.join(OUT_DIR, "transect_geometry.csv"), index=False)

with open(os.path.join(OUT_DIR, "longshore_verdict.json"), "w") as f:
    json.dump({
        "verdict": verdict,
        "best_abs_r": float(best),
        "r_divergence": None if not np.isfinite(r_div) else r_div,
        "r_qs_mean": None if not np.isfinite(r_qs) else r_qs,
        "r_azimuth": None if not np.isfinite(r_az) else r_az,
        "r_alongshore_control": None if not np.isfinite(r_as) else r_as,
        "azimuth_swing_deg": float(az_local.max() - az_local.min()),
        "coherence": float(coherence.mean()),
    }, f, indent=2)

fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].plot(m["alongshore_m"] / 1000, m["shore_azimuth"], color="#7F77DD")
ax[0].set_ylabel("shore azimuth (deg)")
ax[0].set_title(f"local geometry, coherence {coherence.mean():.3f}")
ax[0].grid(alpha=.3)
ax[1].plot(m["alongshore_m"] / 1000, m["divergence"], color="#B8860B")
ax[1].axhline(0, ls=":", color="#666")
ax[1].set_ylabel("-dQs/dx")
ax[1].grid(alpha=.3)
ax[2].plot(m["alongshore_m"] / 1000, m["trend_m_per_yr"], color="#2E7D6F")
ax[2].axhline(0, ls=":", color="#666")
ax[2].set_ylabel("observed trend (m/yr)")
ax[2].set_xlabel("alongshore distance (km)")
ax[2].set_title(f"r = {r_div:+.3f} against divergence")
ax[2].grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "longshore_test.png"), dpi=130)

print("\nsaved: transect_geometry.csv")
print("saved: longshore_verdict.json")
print("saved: longshore_test.png")
banner("DONE")