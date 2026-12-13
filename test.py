import pandas as pd

transects = pd.read_csv(
    "Data/kalido/transect_coordinates.csv"
)

print(transects.columns.tolist())
print("Number of transects:", len(transects))
print(transects.head())