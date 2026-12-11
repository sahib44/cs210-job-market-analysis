"""Score only completed human labels from supplied blind sheets."""
import json
import os
import sqlite3
from pathlib import Path
import pandas as pd
out=Path(os.environ["EVIDENCE"])
db=sqlite3.connect(Path(os.environ["DB_PATH"]).resolve().as_uri()+"?mode=ro",uri=True)
skills=pd.read_sql("select skill_name from skills",db).skill_name.to_list()
codes=set(pd.read_sql("select soc_code from soc_occupations",db).soc_code)
def completed(sheet):
    data=pd.read_csv(out/sheet,keep_default_na=False)
    return data[data.reviewed.astype(str).str.strip().str.lower().isin(["1","yes","true"])]
s=completed("human_skill_sample.csv")
c=completed("human_soc_sample.csv")
res={"skill_completed":len(s),"soc_completed":len(c)}
tp=fp=fn=0
for row in s.itertuples():
    if not row.reviewer.strip():
        raise ValueError("Missing reviewer")
    truth={v.strip().lower() for v in row.gold_skills.split(",") if v.strip()}
    if truth-set(skills):
        raise ValueError("Use canonical dictionary names: "+str(truth-set(skills)))
    found={r[0] for r in db.execute("select skill_name from posting_skills join skills using(skill_id) where job_id=?",(row.job_id,))}
    tp+=len(truth&found); fp+=len(found-truth); fn+=len(truth-found)
if len(s):
    res.update(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)
if len(c):
    if not c.reviewer.str.strip().ne("").all() or not c.gold_soc.isin(codes|{"UNMAPPABLE"}).all():
        raise ValueError("Provide reviewer and a detailed SOC code or UNMAPPABLE")
    j=c.merge(pd.read_csv(out/"soc_answer_key.csv"),on="title_norm",validate="one_to_one")
    j["correct"]=j.gold_soc==j.soc_code
    res["title_accuracy"]=j.correct.mean()
    res["by_method"]=j.groupby("method").correct.agg(["mean","count"]).to_dict("index")
print(json.dumps(res,indent=2,default=float))
