"""Check numerical reference tables without distributing individual records."""
import hashlib
import json
import os
from pathlib import Path
import pandas as pd

def digest(frame):
    ordered = frame.sort_values(list(frame.columns))
    return hashlib.sha256(ordered.to_csv(index=False).encode()).hexdigest()

out = Path(os.environ["OUT_DIR"])
refs = json.loads((Path(__file__).resolve().parents[1] / "results/baseline_reference_hashes.json").read_text())
comparison = {}
for name, expected in refs.items():
    if name == "holdout_actuals":
        frame = pd.read_csv(out / "holdout_predictions.csv")[["job_id", "actual"]]
        matched = digest(frame) == expected
        comparison["holdout"] = {"same_job_ids": matched, "actual_values_equal": matched}
    else:
        comparison[name] = {"same_rows": digest(pd.read_csv(out / name)) == expected}
(Path(os.environ["EVIDENCE"]) / "baseline_comparison.json").write_text(json.dumps(comparison, indent=2))
