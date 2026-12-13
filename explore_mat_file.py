# ============================================================
# Explore O and P structures (actual keys found in the .mat file)
# ============================================================

from scipy.io import loadmat
import numpy as np

MAT_FILE = "./data/shorelines_output.mat"   # oyage actual file path eka

data = loadmat(MAT_FILE)

def explore_struct(struct_array, name):
    print("=" * 60)
    print(f"Exploring '{name}'")
    print("=" * 60)
    print(f"Raw shape: {struct_array.shape}, dtype: {struct_array.dtype}")

    # Case 1: structured array with named fields
    if struct_array.dtype.names is not None:
        fields = struct_array.dtype.names
        print(f"Total fields: {len(fields)}\n")
        for field in fields:
            try:
                value = struct_array[field][0, 0]
                print(f"  {name}.{field}  ->  shape: {value.shape}, dtype: {value.dtype}")
            except Exception as e:
                print(f"  {name}.{field}  ->  (could not inspect: {e})")
    else:
        # Case 2: plain numeric/cell array - just show a preview
        print("No named fields (plain array). Preview:")
        print(struct_array)

    print()

for key in data.keys():
    if key.startswith("__"):
        continue
    explore_struct(data[key], key)

print("=" * 60)
print("Searching for x/y coordinate-like fields in O and P:")
print("=" * 60)
for key in ["O", "P"]:
    if key not in data:
        continue
    arr = data[key]
    if arr.dtype.names is None:
        continue
    coord_fields = [f for f in arr.dtype.names if "x" in f.lower() or "y" in f.lower()
                    or "coast" in f.lower() or "chain" in f.lower()]
    for field in coord_fields:
        try:
            value = arr[field][0, 0]
            print(f"  {key}.{field}  ->  shape: {value.shape}")
            if value.size > 0 and value.size < 20:
                print(f"    values: {value.flatten()}")
        except Exception as e:
            print(f"  {key}.{field}  -> error: {e}")