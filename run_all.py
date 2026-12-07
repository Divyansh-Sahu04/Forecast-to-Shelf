"""Run the whole pipeline: data -> segments -> forecasts -> simulation -> charts."""
import subprocess
import sys
from pathlib import Path

STEPS = ["prepare_data.py", "segment.py", "forecast.py", "simulate.py", "report.py"]
src = Path(__file__).resolve().parent / "src"

for step in STEPS:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, step], cwd=src, check=True)
print("\nDone. Tables in outputs/tables, charts in outputs/figures.")
