from pathlib import Path
import runpy

script_path = Path(__file__).resolve().with_name("Generate coastline file.py")
if not script_path.exists():
    raise FileNotFoundError(f"Could not find target script: {script_path}")

runpy.run_path(str(script_path), run_name="__main__")
