import pandas as pd
import numpy as np

# ============================================================
# 1. FILE PATHS
# ============================================================

INPUT_FILE = "output/shorelineS_chainage.csv"
OUTPUT_FILE = "output/shorelineS_3month_deltaS.csv"


# ============================================================
# 2. LOAD SHORELINES CHAINAGE
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("SHORELINES CHAINAGE")
print("=" * 60)

print("Rows:", len(df))
print(df.head())


# ============================================================
# 3. CONVERT DATE
# ============================================================

df["date"] = pd.to_datetime(df["date"])

# Keep only successful chainage values
df = df.dropna(subset=["shorelineS_chainage"]).copy()

print("\nValid chainage rows:", len(df))


# ============================================================
# 4. CREATE 3-MONTH BLOCKS
# ============================================================

# Example:
# Jan-Mar = 2021Q1
# Apr-Jun = 2021Q2
# Jul-Sep = 2021Q3
# Oct-Dec = 2021Q4

df["block"] = df["date"].dt.to_period("Q")


# ============================================================
# 5. CALCULATE MEAN SHORELINE POSITION FOR EACH BLOCK
# ============================================================

block_df = (
    df.groupby(["transect_id", "block"])
      .agg(
          shorelineS_block_chainage=("shorelineS_chainage", "mean"),
          n_observations=("shorelineS_chainage", "count")
      )
      .reset_index()
)

print("\n3-month block records:", len(block_df))


# ============================================================
# 6. SORT
# ============================================================

block_df = block_df.sort_values(
    ["transect_id", "block"]
).reset_index(drop=True)


# ============================================================
# 7. CALCULATE PREVIOUS BLOCK POSITION
# ============================================================

block_df["previous_chainage"] = (
    block_df.groupby("transect_id")
            ["shorelineS_block_chainage"]
            .shift(1)
)

block_df["previous_block"] = (
    block_df.groupby("transect_id")
            ["block"]
            .shift(1)
)


# ============================================================
# 8. CHECK BLOCKS ARE CONSECUTIVE
# ============================================================

def is_consecutive(row):

    if pd.isna(row["previous_block"]):
        return False

    current = row["block"]
    previous = row["previous_block"]

    return current.ordinal - previous.ordinal == 1


block_df["consecutive"] = block_df.apply(
    is_consecutive,
    axis=1
)


# ============================================================
# 9. CALCULATE SHORELINES DELTA-S
# ============================================================

block_df["shorelineS_delta_s"] = np.where(
    block_df["consecutive"],
    block_df["shorelineS_block_chainage"]
    - block_df["previous_chainage"],
    np.nan
)


# ============================================================
# 10. ADD BLOCK DATE
# ============================================================

# Quarter start date
block_df["block_date"] = (
    block_df["block"]
            .dt.start_time
)

# Convert Period to text before CSV save
block_df["block"] = block_df["block"].astype(str)
block_df["previous_block"] = block_df["previous_block"].astype(str)


# ============================================================
# 11. KEEP VALID DELTA-S
# ============================================================

delta_df = block_df.dropna(
    subset=["shorelineS_delta_s"]
).copy()


# ============================================================
# 12. SAVE
# ============================================================

delta_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 13. REPORT
# ============================================================

print("\n" + "=" * 60)
print("SHORELINES 3-MONTH DELTA-S")
print("=" * 60)

print("Valid Delta-S records:", len(delta_df))

print("\nTransects with Delta-S:")
print(delta_df["transect_id"].nunique())

print("\nDate range:")
print(
    delta_df["block_date"].min(),
    "->",
    delta_df["block_date"].max()
)

print("\nDelta-S statistics:")
print(
    delta_df["shorelineS_delta_s"].describe()
)

print("\nObservations per block:")
print(
    delta_df["n_observations"].value_counts().sort_index()
)

print("\nFirst records:")
print(
    delta_df[
        [
            "transect_id",
            "block",
            "shorelineS_block_chainage",
            "previous_chainage",
            "shorelineS_delta_s",
            "n_observations"
        ]
    ].head(20)
)

print(
    f"\nSaved -> {OUTPUT_FILE}"
)