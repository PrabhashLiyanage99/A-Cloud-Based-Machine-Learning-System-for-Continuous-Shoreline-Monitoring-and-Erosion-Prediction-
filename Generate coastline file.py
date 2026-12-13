# ============================================================
# Generate ShorelineS LDBcoastline file
# ERA5 combined CSV eke (shoreline_cross_lat, shoreline_cross_lon)
# columns walin - transect ekakata ekak, unique reference point
# ganna, coast ekata anuwa order karala, UTM (meters) walata
# convert karala, ShorelineS ta ona Nx2 ASCII (no header) file eka hadanawa
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parent
ERA5_FILE = BASE_DIR / "Data" / "ALL_transects_era5_combined_FINAL.csv"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_FILE = OUTPUT_DIR / "Matagorda_coastline.txt"

# ------------------------------------------------------------
# STEP 1: Data load karala, transect ekakata ekak unique
# reference point ekak ganna (lat, lon fixed - dates walata wenas wenne na)
# ------------------------------------------------------------
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ERA5_FILE)

transect_points = df.groupby("transect_id").agg(
    lat=("shoreline_cross_lat", "first"),
    lon=("shoreline_cross_lon", "first"),
).reset_index()

# ------------------------------------------------------------
# STEP 2: transect_id eke number kotasa (0001, 0002...) extract
# karala, natural order ekata sort karanawa (coast ekata anuwa order)
# ------------------------------------------------------------
import re
def transect_number(tid):
    m = re.match(r".+_(\d+)$", str(tid).strip())
    return int(m.group(1)) if m else 0

transect_points["order"] = transect_points["transect_id"].apply(transect_number)
transect_points = transect_points.sort_values("order").reset_index(drop=True)

print(f"Total unique transects: {len(transect_points)}")
print(transect_points.head())
print(transect_points.tail())

# ------------------------------------------------------------
# STEP 3: lat/lon -> UTM Zone 14N (Texas Gulf Coast) convert karanawa
# ------------------------------------------------------------
transformer = Transformer.from_crs("EPSG:4326", "EPSG:32614", always_xy=True)
x, y = transformer.transform(transect_points["lon"].values, transect_points["lat"].values)

transect_points["x"] = x
transect_points["y"] = y

# ------------------------------------------------------------
# STEP 4: ShorelineS LDB format eka save karanawa
# (Nx2 ASCII file, NO header, space/tab separated)
# ------------------------------------------------------------
with open(OUTPUT_FILE, "w") as f:
    for _, row in transect_points.iterrows():
        f.write(f"{row['x']:.3f} {row['y']:.3f}\n")

print(f"\nSaved: {OUTPUT_FILE}")
print(f"Points: {len(transect_points)}")
print(f"X range: {x.min():.1f} to {x.max():.1f}")
print(f"Y range: {y.min():.1f} to {y.max():.1f}")

# ------------------------------------------------------------
# STEP 5: S.xlimits / S.ylimits ekata ona values print karanawa
# (.m file ekata copy karanna)
# ------------------------------------------------------------
buffer = 500  # meters buffer plot area ekata
print(f"\nMATLAB script ekata copy karanna:")
print(f"S.xlimits=[{x.min()-buffer:.0f} {x.max()+buffer:.0f}];")
print(f"S.ylimits=[{y.min()-buffer:.0f} {y.max()+buffer:.0f}];")