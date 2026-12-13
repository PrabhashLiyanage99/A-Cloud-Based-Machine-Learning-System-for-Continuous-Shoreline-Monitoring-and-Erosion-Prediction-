# import pandas as pd
# import numpy as np

# t = pd.read_csv("Data/kalido/transect_coordinates.csv")

# t["length_m"] = np.sqrt(
#     (t["sea_x"] - t["land_x"])**2 +
#     (t["sea_y"] - t["land_y"])**2
# )

# print(t["length_m"].describe())
# print(t[["transect_id", "length_m"]].head())

import pandas as pd
import numpy as np

FILE = "Data/kalido/shoreline_distance_from_transcent_line_start_point_.csv"

df = pd.read_csv(FILE)

values = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").values.flatten()
values = values[np.isfinite(values)]

print("Count:", len(values))
print("Mean :", np.mean(values))
print("Std  :", np.std(values))
print("Min  :", np.min(values))
print("25%  :", np.percentile(values, 25))
print("50%  :", np.percentile(values, 50))
print("75%  :", np.percentile(values, 75))
print("Max  :", np.max(values))