# ============================================================
# STEP: O.x, O.y walin - transect ekakata chainage time-series
# ekak extract karanawa (ShorelineS predictions)
# ============================================================

from scipy.io import loadmat
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from datetime import datetime, timedelta

MAT_FILE = "./data/shorelines_output.mat"
OUTPUT_CSV = "./output/shorelineS_predictions.csv"

data = loadmat(MAT_FILE)
O = data["O"]

# ------------------------------------------------------------
# STEP 1: x, y, time arrays extract karanawa
# ------------------------------------------------------------
x_all = O["x"][0, 0]        # shape (215, 307)
y_all = O["y"][0, 0]        # shape (215, 307)
timenum_all = O["timenum"][0, 0].flatten()   # shape (307,) - MATLAB datenum

n_points, n_timesteps = x_all.shape
print(f"Coastline points: {n_points}, Timesteps: {n_timesteps}")

# ------------------------------------------------------------
# STEP 2: MATLAB datenum -> Python datetime convert karanawa
# MATLAB datenum: day 1 = 0000-01-01, Python: day 1 = 0001-01-01
# ------------------------------------------------------------
def matlab_datenum_to_datetime(datenum):
    return datetime.fromordinal(int(datenum)) + timedelta(days=datenum % 1) - timedelta(days=366)

dates = [matlab_datenum_to_datetime(d) for d in timenum_all]
print(f"Date range: {dates[0]} to {dates[-1]}")

# ------------------------------------------------------------
# STEP 3: Transect definitions - origin + bearing ona
# ------------------------------------------------------------
# ⭐ IMPORTANT: methata oyage transect origin + bearing data ona.
# Temporary widiyata, generate_coastline_file.py eken labuna
# transect midpoints (ERA5 combined CSV eken) origin widiyata
# use karala, coast-perpendicular bearing ekak approximate karanawa.

TRANSECT_CSV = "./data/ALL_transects_era5_combined_FINAL.csv"
transect_df = pd.read_csv(TRANSECT_CSV)
transect_points = transect_df.groupby("transect_id").agg(
    lat=("shoreline_cross_lat", "first"),
    lon=("shoreline_cross_lon", "first"),
).reset_index()

from pyproj import Transformer
transformer = Transformer.from_crs("EPSG:4326", "EPSG:32614", always_xy=True)
tx, ty = transformer.transform(transect_points["lon"].values, transect_points["lat"].values)
transect_points["x_origin"] = tx
transect_points["y_origin"] = ty

# ------------------------------------------------------------
# STEP 4: Bearing eka approximate karanawa - adjacent transect
# points wala direction eken perpendicular ekak ganna
# (accurate ekata ona - real transect bearing file eken)
# ------------------------------------------------------------
import re
transect_points["order"] = transect_points["transect_id"].apply(
    lambda t: int(re.match(r".+_(\d+)$", t).group(1))
)
transect_points = transect_points.sort_values("order").reset_index(drop=True)

bearings = []
n = len(transect_points)
for i in range(n):
    i0 = max(0, i - 1)
    i1 = min(n - 1, i + 1)
    dx = transect_points["x_origin"].iloc[i1] - transect_points["x_origin"].iloc[i0]
    dy = transect_points["y_origin"].iloc[i1] - transect_points["y_origin"].iloc[i0]
    # coastline direction ekata perpendicular ekak (seaward)
    bearing = np.degrees(np.arctan2(dx, -dy))  # 90 degree rotated
    bearings.append(bearing)
transect_points["bearing"] = bearings

# ------------------------------------------------------------
# STEP 5: Timestep ekakata coastline eka LineString ekak widiyata,
# transect ekakata intersection point ekak soyala chainage ganna
# ------------------------------------------------------------
def calculate_chainage(origin_x, origin_y, bearing_deg, coast_line, max_dist=2000):
    dx = np.sin(np.radians(bearing_deg))
    dy = np.cos(np.radians(bearing_deg))
    far_point = (origin_x + dx * max_dist, origin_y + dy * max_dist)
    transect_line = LineString([(origin_x, origin_y), far_point])

    if not transect_line.intersects(coast_line):
        return np.nan

    intersection = transect_line.intersection(coast_line)
    if intersection.geom_type == "Point":
        return Point(origin_x, origin_y).distance(intersection)
    elif intersection.geom_type == "MultiPoint":
        # multiple intersections - closest ekak ganna
        pts = list(intersection.geoms)
        dists = [Point(origin_x, origin_y).distance(p) for p in pts]
        return min(dists)
    return np.nan

records = []
for t in range(n_timesteps):
    x_t = x_all[:, t]
    y_t = y_all[:, t]
    valid = ~(np.isnan(x_t) | np.isnan(y_t))
    if valid.sum() < 2:
        continue
    coast_line_t = LineString(np.column_stack([x_t[valid], y_t[valid]]))

    for _, row in transect_points.iterrows():
        chainage = calculate_chainage(
            row["x_origin"], row["y_origin"], row["bearing"], coast_line_t
        )
        records.append({
            "transect_id": row["transect_id"],
            "date": dates[t],
            "shorelineS_chainage": chainage,
        })

result_df = pd.DataFrame(records)
result_df.to_csv(OUTPUT_CSV, index=False)

print(f"\nSaved: {OUTPUT_CSV}")
print(f"Total rows: {len(result_df)}")
print(result_df.head(10))