import pandas as pd
import numpy as np
from shapely.geometry import LineString, Point

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

X_FILE = "output/shorelineS_x.csv"
Y_FILE = "output/shorelineS_y.csv"
DATE_FILE = "output/shorelineS_dates.csv"

TRANSECT_FILE = "Data/kalido/transect_coordinates.csv"

OUTPUT_FILE = "output/shorelineS_chainage.csv"


# ------------------------------------------------------------
# 1. Load ShorelineS
# ------------------------------------------------------------

X = pd.read_csv(X_FILE, header=None).values
Y = pd.read_csv(Y_FILE, header=None).values

dates = pd.read_csv(
    DATE_FILE,
    header=None
)[0]

dates = pd.to_datetime(dates)

print("=" * 60)
print("SHORELINES DATA")
print("=" * 60)

print("X shape:", X.shape)
print("Y shape:", Y.shape)
print("Dates:", len(dates))

print("Date range:")
print(dates.min(), "->", dates.max())


# ------------------------------------------------------------
# 2. Load transects
# ------------------------------------------------------------

transects = pd.read_csv(TRANSECT_FILE)

print("\n" + "=" * 60)
print("TRANSECTS")
print("=" * 60)

print("Transects:", len(transects))

required = [
    "transect_id",
    "land_x",
    "land_y",
    "sea_x",
    "sea_y"
]

for col in required:
    if col not in transects.columns:
        raise ValueError(f"Missing column: {col}")


# ------------------------------------------------------------
# 3. Find intersections
# ------------------------------------------------------------

results = []

total_intersections = 0
missing_intersections = 0

for time_idx, date in enumerate(dates):

    # ShorelineS coastline for this timestep
    sx = X[:, time_idx]
    sy = Y[:, time_idx]

    valid = (
        np.isfinite(sx) &
        np.isfinite(sy)
    )

    sx = sx[valid]
    sy = sy[valid]

    if len(sx) < 2:
        print(f"[WARN] Not enough shoreline points at {date}")
        continue

    coastline = LineString(
        list(zip(sx, sy))
    )

    for _, row in transects.iterrows():

        tid = int(row["transect_id"])

        land = Point(
            float(row["land_x"]),
            float(row["land_y"])
        )

        sea = Point(
            float(row["sea_x"]),
            float(row["sea_y"])
        )

        transect_line = LineString([
            (land.x, land.y),
            (sea.x, sea.y)
        ])

        intersection = coastline.intersection(
            transect_line
        )

        chainage = np.nan
        ix = np.nan
        iy = np.nan
        status = "no_intersection"

        # Normal case: one intersection
        if isinstance(intersection, Point):

            ix = intersection.x
            iy = intersection.y

            # Distance along transect from land point
            chainage = transect_line.project(
                intersection
            )

            status = "intersection"

            total_intersections += 1

        # Sometimes multiple intersection points
        elif intersection.geom_type == "MultiPoint":

            points = list(intersection.geoms)

            # choose first intersection from land side
            distances = [
                transect_line.project(p)
                for p in points
            ]

            best_idx = np.argmin(distances)

            p = points[best_idx]

            ix = p.x
            iy = p.y

            chainage = distances[best_idx]

            status = "multi_intersection"

            total_intersections += 1

        else:

            missing_intersections += 1


        results.append({
            "transect_id": tid,
            "date": date,
            "intersection_x": ix,
            "intersection_y": iy,
            "shorelineS_chainage": chainage,
            "status": status
        })


# ------------------------------------------------------------
# 4. Save
# ------------------------------------------------------------

df = pd.DataFrame(results)

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# 5. Report
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("RESULT")
print("=" * 60)

print("Rows:", len(df))

print(
    "Successful intersections:",
    df["shorelineS_chainage"].notna().sum()
)

print(
    "Missing intersections:",
    df["shorelineS_chainage"].isna().sum()
)

success_rate = (
    df["shorelineS_chainage"].notna().mean()
    * 100
)

print(
    f"Success rate: {success_rate:.1f}%"
)

print("\nChainage statistics:")

print(
    df["shorelineS_chainage"].describe()
)

print("\nStatus:")

print(
    df["status"].value_counts()
)

print(
    f"\nSaved -> {OUTPUT_FILE}"
)