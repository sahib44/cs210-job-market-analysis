"""Run the whole pipeline in order:  python src/run_all.py"""
import subprocess, sys
from pathlib import Path
here = Path(__file__).parent
for s in ["01_build_db.py", "02_crosswalk_bls.py", "03_clustering.py", "04_sql_analysis_indexing.py",
          "05_missing_salary.py", "06_salary_models.py", "07_bls_compare.py"]:
    print(f"\n===== {s} =====", flush=True)
    r = subprocess.run([sys.executable, str(here / s)], cwd=here)
    if r.returncode:
        sys.exit(f"{s} failed")
