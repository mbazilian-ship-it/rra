"""Run the whole analysis in order. Usage:

    python run_all.py              # assemble data, fit model, make estimates and figures (about 1-2 minutes)
    python run_all.py --validate   # also run cross-validation and sensitivity checks (about 5-10 more minutes)
"""
import subprocess
import sys

steps = ["src/assemble.py", "src/model.py", "src/analysis.py"]
if "--validate" in sys.argv:
    steps.append("src/validate.py")

for s in steps:
    print(f"\n===== Running {s} =====")
    subprocess.run([sys.executable, s], check=True, cwd=None)
print("\nAll done. Results are in the outputs/ folder.")
