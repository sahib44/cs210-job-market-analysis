#!/usr/bin/env bash
# Usage: bash review/reproduce.sh /path/to/archive.zip /path/to/workbook.xlsx /new/run/directory
set -euo pipefail
if [ "$#" -ne 3 ]; then echo "Expected LinkedIn ZIP, OEWS workbook and an unused run directory" >&2; exit 2; fi
project=$(cd "$(dirname "$0")/.." && pwd)
export LINKEDIN_ARCHIVE=$(realpath "$1")
workbook=$(realpath "$2")
run=$(realpath -m "$3")
mkdir "$run"
export RAW_DIR="$run/raw" DB_PATH="$run/jobs.db" OUT_DIR="$run/outputs" FIG_DIR="$run/figures"
export EVIDENCE="$run/evidence" MPLCONFIGDIR="$run/mpl" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CV_FOLDS=3 RF_TREES=60 SALARY_TIME_BUDGET=86400 CLUSTER_FIT_N=20000
mkdir "$RAW_DIR" "$EVIDENCE"
python - "$workbook" <<'PY'
import hashlib,importlib.util,os,shutil,sys,zipfile
from pathlib import Path
assert importlib.util.find_spec("rapidfuzz") is None, "Use the documented environment without rapidfuzz for the fallback crosswalk."
raw=Path(os.environ["RAW_DIR"]); src=Path(os.environ["LINKEDIN_ARCHIVE"]); book=Path(sys.argv[1])
for f,want in [(src,"4890ecccfdbd6b7ec0e57af6012cae2e960ba74c10702f5957be365469acc7a4"),(book,"904b7d452be92d354a8edae8d81a1883aba5a95b0f1535c3a426907644804650")]:
    with f.open("rb") as h:
        if hashlib.file_digest(h,"sha256").hexdigest()!=want:
            raise SystemExit("Source checksum mismatch: "+f.name)
with zipfile.ZipFile(src) as z:
    for name in ["postings.csv","jobs/job_industries.csv","mappings/industries.csv"]:
        dst=raw/name; dst.parent.mkdir(exist_ok=True)
        with z.open(name) as inp,dst.open("xb") as out: shutil.copyfileobj(inp,out)
shutil.copyfile(book,raw/"bls_oews_state.xlsx")
PY
python -u "$project/src/run_all.py" 2>&1 | tee "$run/baseline.log"
grep -qx "ALL DONE" "$run/baseline.log"
python "$project/review/compare_baseline.py"
python "$project/review/check_inputs.py"
python "$project/review/validation_samples.py" | tee "$EVIDENCE/disclosure_test.txt"
python "$project/review/score_labels.py" > "$EVIDENCE/label_status.json"
python "$project/review/role_check.py"
python "$project/review/salary_check.py"
python "$project/review/compare_wages.py"
python "$project/review/verify_results.py"
