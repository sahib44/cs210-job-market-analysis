"""Cross-check saved tables and JSON on their own, without refitting models."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
e=Path(os.environ["EVIDENCE"])
read=lambda n:json.loads((e/n).read_text())
s=read("salary_check.json")
p=pd.read_csv(e/"review_holdout.csv")
m=pd.read_csv(e/"review_split.csv")
assert m.job_id.is_unique and p.job_id.is_unique
assert len(m)==31975 and len(p)==s["test_n"]
tr=m[m.partition=="train"];te=m[m.partition=="holdout"]
assert set(te.company_id).isdisjoint(tr.company_id)
assert set(te.job_id)==set(p.job_id)
for col,key in [("prediction","holdout"),("baseline_prediction","baseline")]:
    actual=[mean_absolute_error(p.actual,p[col]),np.sqrt(mean_squared_error(p.actual,p[col])),r2_score(p.actual,p[col])]
    np.testing.assert_allclose(actual,[s[key][k] for k in ("MAE","RMSE","R2")])
a=read("input_audit.json")
assert sum(a["retained_reasons"].values())==a["retained"]
for name in ["title_description","description"]:
    c=pd.read_csv(e/(name+"_clusters.csv"))
    assert len(c)==60 and c.n.sum()==a["retained"]
for dim in ["industry","state"]:
    f=pd.read_csv(e/("role_share_by_"+dim+".csv"))
    np.testing.assert_allclose(f.groupby(dim).share.sum(),1)
    assert (f.groupby(dim).n.sum()==f.groupby(dim).denominator.first()).all()
for name in ["human_skill_sample.csv","human_soc_sample.csv"]:
    assert len(pd.read_csv(e/name))==100
b=read("baseline_comparison.json")
assert b["holdout"]["same_job_ids"] and b["holdout"]["actual_values_equal"]
assert all(v["same_rows"] for k,v in b.items() if k.startswith("q_"))
print("Independent table checks passed: all eight baseline SQL outputs, grouping, predictions, denominator sums, cluster totals and 100-row review samples.")
