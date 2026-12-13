"""
feasibility_check_kalido_v2.py
===========================================================
STEP 2 for the Kalido pipeline.

Reads what setup_kalido_data.py produced and answers ONE
question: "Is it worth building a model on this data?"

Runs the same checks used on Matagorda so the answers can be
compared directly:

    1  Ridge predictability probe (R^2 ceiling)
       This bounds what ANY model could achieve. Matagorda hit
       R^2 = 0.176 at 3-month blocks; anything above that here
       is a good sign.

    2  Signal-to-noise decomposition at 1/3/6-month timescales
       Confirms whether the movement is bigger than measurement
       error. Matagorda SNR at 3 months: 3.40.

    3  Monsoon signal in the shoreline itself
       Kalido's ERA5 SW/NE Hs ratio is 2.17 -- does that
       translate into a measurable shoreline response?

    4  ERA5 join validation
       Confirms the daily ERA5 file lines up with the CoastSat
       dates and blocks.

INPUT
    output/kalido_transect_geometry.csv
    output/kalido_chainage_flagged.csv
    Data/era5_daily_kalido_all.csv

OUTPUT
    output/kalido_feasibility.json
    output/kalido_feasibility.png    (3-panel diagnostic)

Run:
    cd "D:\\Shoeline Research"
    python feasibility_check_kalido_v2.py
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

from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).parent
OUT_DIR     = PROJECT_DIR / "output"

CHAIN_CSV = OUT_DIR / "kalido_chainage_flagged.csv"
GEOM_CSV  = OUT_DIR / "kalido_transect_geometry.csv"
ERA5_CSV  = PROJECT_DIR / "Data" / "era5_daily_kalido_all.csv"

TIMESCALES = [1, 3, 6]

# Matagorda reference, for side-by-side context
REF = dict(
    ridge_r2_1mo=0.056, ridge_r2_3mo=0.176, ridge_r2_6mo=0.310,
    snr_3mo=3.40, snr_6mo=5.12,
    persistence_mae_3mo=8.11, noise_floor_3mo=5.02,
    skill_final=0.0175, skill_std=0.088,
    monsoon_hs_ratio=1.0,
)


def banner(t):
    print("\n" + "=" * 64)
    print(t)
    print("=" * 64)


def block_idx(dt, months):
    """Integer block id -- no pd.to_period multiplier bug."""
    return ((dt.dt.year * 12 + (dt.dt.month - 1)) // months).astype(np.int64)


findings = {}


# ==========================================================
banner("LOADING")

for f in [CHAIN_CSV, GEOM_CSV, ERA5_CSV]:
    if not f.exists():
        print(f"MISSING: {f}")
        if f == ERA5_CSV:
            print("   ERA5 join checks will be skipped.")
        else:
            sys.exit("STOP: run setup_kalido_data.py first.")

cs = pd.read_csv(CHAIN_CSV, parse_dates=["obs_date"])
geom = pd.read_csv(GEOM_CSV)
print(f"chainage rows : {len(cs):,}")
print(f"transects     : {geom['transect_id'].nunique()}")

era = None
if ERA5_CSV.exists():
    era = pd.read_csv(ERA5_CSV, parse_dates=["date"])
    era = era.dropna(subset=["date", "Hs_mean"])
    print(f"ERA5 rows     : {len(era):,}")
    print(f"ERA5 cells    : {era['cell_id'].nunique() if 'cell_id' in era.columns else 1}")


# ==========================================================
# Restrict to wave-driven periods only
# ==========================================================
work = cs[cs["wave_driven"] == 1].copy()
periods_here = sorted(work["period"].unique())
print(f"\nwave-driven periods : {', '.join(periods_here)}")
print(f"wave-driven rows    : {len(work):,}")

# For Kalido specifically: pre-nourishment is tiny, use post
pre = work[work["period"] == "pre_nourishment"]
post = work[work["period"] == "post_nourishment"]
print(f"   pre_nourishment  : {len(pre):>6} rows ({pre['obs_date'].nunique()} dates)")
print(f"   post_nourishment : {len(post):>6} rows ({post['obs_date'].nunique()} dates)")

TRAIN_PERIOD = "post_nourishment" if len(post) > len(pre) else "pre_nourishment"
work = work[work["period"] == TRAIN_PERIOD].copy()
print(f"\nusing '{TRAIN_PERIOD}' for feasibility analysis "
      f"({len(work):,} rows, {work['obs_date'].nunique()} dates)")
findings["train_period"] = TRAIN_PERIOD


# ==========================================================
banner("CHECK 1  ERA5 spatial coverage")

if era is not None:
    ncells = era["cell_id"].nunique() if "cell_id" in era.columns else 1
    n_transects = geom["transect_id"].nunique()
    print(f"ERA5 cells       : {ncells}")
    print(f"transects        : {n_transects}")
    print(f"transects per cell: {n_transects/ncells:.1f}")

    n_blocks_3mo = era.assign(b=block_idx(era["date"], 3))["b"].nunique()
    unique_patterns = ncells * n_blocks_3mo
    print(f"3-month blocks   : {n_blocks_3mo}")
    print(f"unique patterns  : {ncells} x {n_blocks_3mo} = {unique_patterns}")
    print(f"   (Matagorda had 336 patterns)")
    findings["era5_cells"] = int(ncells)
    findings["unique_wave_patterns"] = int(unique_patterns)


# ==========================================================
banner("CHECK 2  Monsoon signal in the SHORELINE (not just waves)")

# Kalido ERA5 already showed SW/NE Hs ratio 2.17. Does that
# translate into measurable chainage movement?
m = work["obs_date"].dt.month
work["season"] = np.where(m.isin([5,6,7,8,9]), "SW",
                 np.where(m.isin([12,1,2]), "NE", "inter"))

print(f"{'season':<10}{'obs':>8}{'dates':>8}{'mean chainage':>16}{'sd':>8}")
print("-" * 50)
means = {}
for s in ["SW", "NE", "inter"]:
    g = work[work["season"] == s]
    if not len(g):
        continue
    means[s] = g["chainage"].mean()
    print(f"{s:<10}{len(g):>8}{g['obs_date'].nunique():>8}"
          f"{g['chainage'].mean():>16.2f}{g['chainage'].std():>8.2f}")

if "SW" in means and "NE" in means:
    shift = means["NE"] - means["SW"]
    print(f"\nNE - SW mean chainage shift : {shift:+.2f} m")
    print("Positive = wider beach after the calm NE monsoon.")
    print("Matagorda had no comparable seasonal shift.")
    findings["monsoon_shoreline_shift_m"] = float(shift)

    # Per-transect version, more robust
    per_t_shift = []
    for tid, g in work.groupby("transect_id"):
        sw = g[g["season"] == "SW"]["chainage"].mean()
        ne = g[g["season"] == "NE"]["chainage"].mean()
        if np.isfinite(sw) and np.isfinite(ne):
            per_t_shift.append(ne - sw)
    per_t_shift = np.array(per_t_shift)
    print(f"\nper-transect NE-SW (n={len(per_t_shift)}) : "
          f"{per_t_shift.mean():+.2f} +/- {per_t_shift.std():.2f} m")
    print(f"transects with positive shift : {(per_t_shift>0).sum()}"
          f" / {len(per_t_shift)} "
          f"({100*(per_t_shift>0).mean():.0f}%)")
    if (per_t_shift > 0).mean() > 0.7:
        print("STRONG: most transects show the expected seasonal cycle.")
    elif (per_t_shift > 0).mean() > 0.55:
        print("MODERATE: majority of transects show the pattern.")
    else:
        print("WEAK: seasonal effect not consistent across transects.")


# ==========================================================
banner("CHECK 3  Signal-to-noise at 1/3/6 months")

# Aggregate to blocks, compute step sd at each timescale
print(f"{'window':>8}{'blocks':>10}{'dS sd':>9}{'noise':>8}"
      f"{'signal':>9}{'SNR':>7}   Matagorda")
print("-" * 62)

# noise per obs from the setup summary
NOISE_PER_OBS = 8.09  # confirmed from earlier

snr_rows = []
for W in TIMESCALES:
    w = work.copy()
    w["b"] = block_idx(w["obs_date"], W)
    blk = (w.groupby(["transect_id", "b"])
             .agg(ch=("chainage", "mean"), n=("chainage", "size"))
             .reset_index())
    blk = blk[blk["n"] >= 2].sort_values(["transect_id", "b"])
    if len(blk) < 50:
        print(f"{W:>6}mo  too few blocks ({len(blk)}) -- skipped")
        continue
    blk["dS"] = blk.groupby("transect_id")["ch"].diff()
    blk["adj"] = blk.groupby("transect_id")["b"].diff() == 1
    d = blk[blk["adj"]].dropna(subset=["dS"])
    if len(d) < 30:
        continue

    obs_sd = float(d["dS"].std())
    obs_per_block = blk["n"].mean()
    noise_diff = NOISE_PER_OBS * np.sqrt(2 / obs_per_block)
    signal = float(np.sqrt(max(obs_sd**2 - noise_diff**2, 0)))
    snr = signal / noise_diff if noise_diff > 0 else np.nan
    ref = (f"SNR {REF['snr_3mo']:.2f}" if W == 3
           else f"SNR {REF['snr_6mo']:.2f}" if W == 6 else "--")
    snr_rows.append(dict(window=W, n=len(d), obs_sd=obs_sd,
                         noise=noise_diff, signal=signal, snr=snr))
    print(f"{W:>6}mo{len(d):>10}{obs_sd:>9.2f}{noise_diff:>8.2f}"
          f"{signal:>9.2f}{snr:>7.2f}   {ref}")

SNR = pd.DataFrame(snr_rows)
if len(SNR):
    best = SNR.loc[SNR["snr"].idxmax()]
    print(f"\nbest timescale by SNR: {int(best['window'])} months "
          f"(SNR {best['snr']:.2f})")
    findings["best_snr_window"] = int(best["window"])
    findings["best_snr"] = float(best["snr"])


# ==========================================================
banner("CHECK 4  Ridge predictability probe (the real ceiling)")

if era is None:
    print("ERA5 not available -- skipping probe")
else:
    # Build ERA5 features per timescale, merge with shoreline dS
    era_f = era.copy()
    era_f["E"] = era_f["Hs_mean"] ** 2
    if "Hs_max" in era_f.columns:
        era_f["E_pk"] = era_f["Hs_max"] ** 2

    print(f"{'window':>8}{'samples':>10}{'features':>10}{'CV R2':>9}"
          f"{'max skill':>12}   Matagorda")
    print("-" * 62)

    probe_rows = []
    for W in TIMESCALES:
        # Aggregate ERA5 to blocks
        e = era_f.copy()
        e["b"] = block_idx(e["date"], W)
        agg = {"Hs_mean": ["mean", "std", "max"],
               "E": ["mean", "max"]}
        if "Tp_mean" in e.columns:
            agg["Tp_mean"] = "mean"
        if "wind_speed" in e.columns:
            agg["wind_speed"] = ["mean", "max"]
        wav = e.groupby("b").agg(agg)
        wav.columns = ["_".join(c).strip("_") for c in wav.columns]
        wav = wav.fillna(0.0)
        wav["mo_sin"] = np.sin(2*np.pi*(wav.index * W % 12)/12)
        wav["mo_cos"] = np.cos(2*np.pi*(wav.index * W % 12)/12)
        for c in ["Hs_mean_mean", "E_mean", "Hs_mean_max"]:
            if c in wav.columns:
                wav[f"{c}_l1"] = wav[c].shift(1)
        wav = wav.dropna()

        # Shoreline dS at same timescale
        w = work.copy()
        w["b"] = block_idx(w["obs_date"], W)
        blk = (w.groupby(["transect_id", "b"])
                 .agg(ch=("chainage", "mean"), n=("chainage", "size"))
                 .reset_index())
        blk = blk[blk["n"] >= 2].sort_values(["transect_id", "b"])
        blk["dS"] = blk.groupby("transect_id")["ch"].diff()
        blk["adj"] = blk.groupby("transect_id")["b"].diff() == 1
        d = blk[blk["adj"]].dropna(subset=["dS"])
        d = d.merge(wav, left_on="b", right_index=True, how="inner")
        if len(d) < 60:
            continue

        F = list(wav.columns)
        X, y = d[F].values, d["dS"].values
        try:
            r2 = float(cross_val_score(Ridge(1.0), X, y, cv=5,
                                       scoring="r2").mean())
        except Exception as e:
            print(f"{W:>6}mo   ridge failed: {str(e)[:30]}")
            continue
        max_skill = 1 - np.sqrt(max(1-r2, 0)) if r2 > 0 else r2
        mref = REF.get(f"ridge_r2_{W}mo", 0)
        probe_rows.append(dict(window=W, n=len(d), n_features=len(F),
                               r2=r2, max_skill=max_skill))
        print(f"{W:>6}mo{len(d):>10}{len(F):>10}{r2:>9.4f}"
              f"{max_skill:>+12.4f}   R2 {mref:.3f}")

    P = pd.DataFrame(probe_rows)
    print("\nmax skill = 1 - sqrt(1 - R2): best any model could reach.")
    if len(P):
        best_probe = P.loc[P["r2"].idxmax()]
        print(f"\nbest timescale: {int(best_probe['window'])} months "
              f"(R2 {best_probe['r2']:.4f}, ceiling {best_probe['max_skill']:+.4f})")
        findings["best_probe_window"] = int(best_probe["window"])
        findings["best_probe_r2"] = float(best_probe["r2"])
        findings["max_achievable_skill"] = float(best_probe["max_skill"])


# ==========================================================
banner("VERDICT")

pass_snr = findings.get("best_snr", 0) > 2.0
pass_probe = findings.get("max_achievable_skill", 0) > 0.10
pass_monsoon = abs(findings.get("monsoon_shoreline_shift_m", 0)) > 1.0
pass_era5 = findings.get("era5_cells", 0) >= 1

criteria = {
    "SNR > 2 (learnable in principle)": pass_snr,
    "predictability ceiling > +0.10": pass_probe,
    "monsoon signal in chainage > 1 m": pass_monsoon,
    "ERA5 coverage present": pass_era5,
}
for k, v in criteria.items():
    print(f"   {'PASS' if v else 'FAIL'}   {k}")

npass = sum(criteria.values())
print(f"\npassed {npass} of {len(criteria)}")
findings["checks_passed"] = int(npass)

print()
if npass >= 3:
    print(">>> PROCEED. Kalido shows real signal despite the smaller record.")
    print(">>> Build the pipeline and try three transfer strategies:")
    print(">>>   A: train from scratch on Kalido")
    print(">>>   B: warm-start from Matagorda weights, fine-tune")
    print(">>>   C: B + physics regulariser (variance-reducer)")
elif npass >= 2:
    print(">>> WEAK GO. Some conditions marginal. Build the pipeline but")
    print(">>> set expectations by the ceiling above, not by hope.")
else:
    print(">>> WEAK. Report the ceiling as a finding rather than pushing")
    print(">>> for a working prediction model. Consider site-averaged")
    print(">>> chainage instead of per-transect (raises SNR).")

print("\nMatagorda reference for context:")
print(f"   noise per obs    8.22 m  (Kalido: 8.09 m)")
print(f"   ridge R2 (3mo)   0.176")
print(f"   final skill      +{REF['skill_final']:.4f} +/- {REF['skill_std']:.3f}")


# ==========================================================
banner("SAVING")

feas_path = OUT_DIR / "kalido_feasibility.json"
with open(feas_path, "w") as f:
    json.dump(findings, f, indent=2)
print(f"  {feas_path.name}")

# 3-panel plot
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))

if len(SNR):
    ax[0].plot(SNR["window"], SNR["snr"], "o-", color="#2E7D6F", lw=2, ms=8)
    ax[0].axhline(2.0, ls="--", color="#999", label="learnable threshold")
    ax[0].set_xlabel("months")
    ax[0].set_ylabel("SNR")
    ax[0].set_title("Signal to noise")
    ax[0].legend()
    ax[0].grid(alpha=.3)

if len(P):
    ax[1].plot(P["window"], P["r2"], "s-", color="#7F77DD", lw=2, ms=8,
               label="Kalido")
    # Matagorda reference
    mr = [(1, 0.056), (3, 0.176), (6, 0.310)]
    ax[1].plot([m[0] for m in mr], [m[1] for m in mr], "^--",
               color="#B8860B", label="Matagorda")
    ax[1].set_xlabel("months")
    ax[1].set_ylabel("Ridge R2 (predictability ceiling)")
    ax[1].set_title("Predictability ceiling")
    ax[1].legend()
    ax[1].grid(alpha=.3)

# monsoon per-transect shift histogram
if "monsoon_shoreline_shift_m" in findings:
    per_t_shift = []
    for tid, g in work.groupby("transect_id"):
        sw = g[g["season"] == "SW"]["chainage"].mean()
        ne = g[g["season"] == "NE"]["chainage"].mean()
        if np.isfinite(sw) and np.isfinite(ne):
            per_t_shift.append(ne - sw)
    ax[2].hist(per_t_shift, bins=20, color="#B8860B", alpha=0.7,
               edgecolor="#666")
    ax[2].axvline(0, ls="--", color="#999")
    ax[2].set_xlabel("NE - SW chainage (m)")
    ax[2].set_ylabel("transects")
    ax[2].set_title("Monsoon signal per transect")
    ax[2].grid(alpha=.3)

plt.tight_layout()
png_path = OUT_DIR / "kalido_feasibility.png"
plt.savefig(png_path, dpi=130)
print(f"  {png_path.name}")

banner("DONE")
print("If the verdict is GO or WEAK GO:")
print("  next  python combine_and_prepare_kalido.py")