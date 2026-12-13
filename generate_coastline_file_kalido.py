# generate_coastline_file_kalido.py
import pandas as pd
import numpy as np
from pyproj import Transformer

# --- Load transect geometry + chainage (post-nourishment first date) ---
transects = pd.read_csv('Data/kalido/transect_coordinates.csv')
chainage = pd.read_csv('Data/kalido/shoreline_distance_from_transcent_line_start_point.csv')

date_cols = chainage.columns[1:]
dates = pd.to_datetime(date_cols)
first_post = dates[dates >= '2021-01-01'].min()
col_name = date_cols[dates == first_post][0]
print(f"Using base date: {first_post.date()}  (column: {col_name})")

# --- UTM converter: WGS84 lat/lon -> UTM Zone 44N (Sri Lanka) ---
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True)

tcol = chainage.columns[0]
gcols = transects.columns.tolist()
gcol_id = gcols[0]
num_cols = [c for c in gcols if c != gcol_id]

points = []
for _, row in chainage.iterrows():
    tid = row[tcol]
    ch_val = row[col_name]
    if pd.isna(ch_val):
        continue

    grow = transects[transects[gcol_id] == tid]
    if grow.empty:
        continue
    grow = grow.iloc[0]

    # ADAPT these column indices to match your actual transect_coordinates.csv
    # (same land_lat/land_lon/sea_lat/sea_lon logic as combine_and_prepare_kalido_v2.py Stage 1)
    land_lat, land_lon, sea_lat, sea_lon = [float(grow[c]) for c in num_cols[:4]]

    dy = sea_lat - land_lat
    dx = sea_lon - land_lon
    bearing = np.degrees(np.arctan2(dx, dy)) % 360
    shore_az = np.radians((bearing + 90) % 360)

    # start point in UTM
    x0, y0 = to_utm.transform(land_lon, land_lat)
    x = x0 + ch_val * np.sin(shore_az)
    y = y0 + ch_val * np.cos(shore_az)

    points.append({'transect_id': tid, 'x': x, 'y': y})

df = pd.DataFrame(points).sort_values('transect_id')

# --- Save ASCII file (Nx2, NO header) for ShorelineS ---
df[['x', 'y']].to_csv('Data/kalido_coastline.txt', sep=' ',
                       header=False, index=False)

xmin, xmax = df['x'].min() - 500, df['x'].max() + 500
ymin, ymax = df['y'].min() - 500, df['y'].max() + 500

print(f"\nSaved {len(df)} points -> Data/kalido_coastline.txt")
print(f"S.xlimits=[{xmin:.0f} {xmax:.0f}];")
print(f"S.ylimits=[{ymin:.0f} {ymax:.0f}];")