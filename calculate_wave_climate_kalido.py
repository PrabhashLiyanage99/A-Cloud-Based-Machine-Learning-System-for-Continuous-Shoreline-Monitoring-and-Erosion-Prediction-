# calculate_wave_climate_kalido.py
import pandas as pd
import numpy as np

era5 = pd.read_csv('Data/era5_daily_kalido_all.csv')
era5['date'] = pd.to_datetime(era5['date'])

# Post-nourishment calibration window (match reftime/endofsimulation you'll set in .m)
mask = era5['date'] >= '2021-01-01'
d = era5[mask]

# Average across the 2 ERA5 cells if not already averaged
if 'cell_id' in d.columns:
    d = d.groupby('date')[['Hs_max','Dir_mean']].mean().reset_index()

Hso = d['Hs_max'].mean()

# Circular mean for direction (degrees), since 359 deg and 1 deg average != 180
dir_rad = np.radians(d['Dir_mean'])
mean_sin = np.sin(dir_rad).mean()
mean_cos = np.cos(dir_rad).mean()
phiw0 = np.degrees(np.arctan2(mean_sin, mean_cos)) % 360

# Circular spread (deg)
R = np.sqrt(mean_sin**2 + mean_cos**2)
spread = np.degrees(np.sqrt(-2 * np.log(R))) if R > 0 else 40

g = 9.81
Hs_exceeded = np.percentile(d['Hs_max'], 99.86)  # ~12hr/yr exceedance

if 'Tp_mean' in d.columns:
    Te = d['Tp_mean'].mean()
else:
    Te = 8.0

dc = 2.28 * Hs_exceeded - 68.5 * (Hs_exceeded**2 / (g * Te**2))
print(f"S.d={dc:.1f};  % Hallermeier depth of closure (Te={Te:.1f}s, Hs_exceeded={Hs_exceeded:.2f}m)")

print(f"S.Hso_in={Hso:.2f};")
print(f"S.Hso={Hso:.2f};")
print(f"S.phiw0={phiw0:.0f};")
print(f"S.spread={spread:.0f};")

