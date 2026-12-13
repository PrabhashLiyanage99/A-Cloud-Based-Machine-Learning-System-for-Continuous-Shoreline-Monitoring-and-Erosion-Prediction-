# Kalido Beach Shoreline Simulation UI

Interactive dark-theme Streamlit dashboard for inspecting a SHORELINES MATLAB output file. The interface and Plotly charts are optimized for final-presentation display.

## Run on Windows PowerShell

```powershell
cd kalido_shoreline_ui
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The included `shorelines_output.mat` loads automatically. A different compatible `.mat` output can be uploaded from the sidebar.

## Dashboard sections

- shoreline evolution with selectable model state
- point-by-time relative displacement heatmap
- final displacement by shoreline point
- stored wave forcing and constant-forcing warnings
- run assumptions (structures, nourishment and transport)
- downloadable selected-state table

The relative displacement sign follows a calculated local normal. Verify the landward/seaward orientation before labeling positive or negative values as erosion or accretion.
