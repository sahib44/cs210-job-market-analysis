"""Company holdout locked before grouped CV. Baseline and three ridge ablations."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
stage = importlib.import_module("06_salary_models")
from skills_list import SKILLS, extract_skills

out = Path(os.environ["EVIDENCE"])
db = sqlite3.connect(Path(os.environ["DB_PATH"]).resolve().as_uri()+"?mode=ro",uri=True)
d = pd.read_sql("""select p.job_id,p.company_id,p.title,p.description,p.experience_level,p.work_type,
                   l.state,s.annual_mid from postings p join salaries s using(job_id)
                   join locations l using(location_id) order by job_id""",db)
# Use the pre-written skills dictionary, independent of corpus frequencies.
d[stage.CATS]=d[stage.CATS].fillna("Unknown")
money = re.compile(r"[$£€]|\b(?:usd|dollars?|salary|salaries|compensation|hourly|annually|per\s+(?:hour|year|annum)|pay\s+(?:rate|range))\b|\b\d{2,3}(?:[,.]\d+)?\s*k\b|\b\d{1,3},\d{3}\b|\b\d{5,7}\b",re.I)
def scrub(value):
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+|[\n;|]",value) if not money.search(s))
leak = {}
for field in ["title","description"]:
    leak[field+"_flagged_before"]=int(d[field].str.contains(money).sum())
    d[field]=d[field].map(scrub)
    leak[field+"_flagged_after"]=int(d[field].str.contains(money).sum())
d["text"]=d.title+" "+d.description
cols = ["skill_"+name.replace(" ","_") for name in SKILLS]
positions = {name:i for i,name in enumerate(SKILLS)}
flags = np.zeros((len(d),len(cols)),dtype=np.uint8)
for row, text in enumerate(d.text):
    for name in extract_skills(text):
        flags[row,positions[name]] = 1
d = pd.concat([d,pd.DataFrame(flags,index=d.index,columns=cols)],axis=1)

# Group aliases or syndicated descriptions can cross a company boundary. Purge training copies.
d["fingerprint"]=d.description.str.lower().str.replace(r"\s+"," ",regex=True).str.strip().map(
    lambda t: hashlib.sha256(t.encode()).hexdigest() if t else "")
def purge(train, validation):
    seen=set(validation.fingerprint)-{""}
    return train[~train.fingerprint.isin(seen)]
train_indices,test_indices=next(GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=2026).split(d,groups=d.company_id))
train0,test=d.iloc[train_indices],d.iloc[test_indices]
train=purge(train0,test)
assert set(train.company_id).isdisjoint(test.company_id)
folds=[]
for a,b in GroupKFold(3).split(train,groups=train.company_id):
    fit,val=purge(train.iloc[a],train.iloc[b]),train.iloc[b]
    assert set(fit.company_id).isdisjoint(val.company_id)
    folds.append((fit,val))
scores=[]
for kind,feat in [("baseline","none"),("ridge","structured"),("ridge","text"),("ridge","both")]:
    maes=[]
    for fit,val in folds:
        pred,_=stage.fit_predict(kind,feat,cols,fit,val)
        maes.append(float(np.abs(val.annual_mid-pred).mean()))
    scores.append({"model":kind,"features":feat,"fold_mae":maes,"mean_mae":float(np.mean(maes))})
winner=min(scores,key=lambda r:r["mean_mae"])
pred,_=stage.fit_predict(winner["model"],winner["features"],cols,train,test)
metrics=stage.metrics(test.annual_mid,pred)
baseline=np.full(len(test),train.annual_mid.mean())
rows=pd.DataFrame({"job_id":test.job_id,"company_id":test.company_id,"actual":test.annual_mid,
                   "prediction":pred,"baseline_prediction":baseline,"state":test.state})
rows.to_csv(out/"review_holdout.csv",index=False)
rows.assign(abs_error=abs(rows.actual-rows.prediction)).groupby("state").agg(
    n=("job_id","size"),mae=("abs_error","mean")).query("n>=100").to_csv(out/"review_state_error.csv")
pd.DataFrame({"job_id":d.job_id,"company_id":d.company_id,"partition":np.where(d.index.isin(test.index),"holdout",
              np.where(d.index.isin(train.index),"train","purged"))}).to_csv(out/"review_split.csv",index=False)
result={"seed":2026,"companies_train":train.company_id.nunique(),"companies_test":test.company_id.nunique(),
        "train_n":len(train),"test_n":len(test),"company_overlap":0,"cross_company_duplicate_train_rows_purged":len(train0)-len(train),
        "cv_validation_rows":[len(v) for _,v in folds],"leak_scan":leak,"selection":scores,"winner":winner["features"],
        "holdout":metrics,"baseline":stage.metrics(test.annual_mid,baseline),"absolute_error_median":np.median(abs(test.annual_mid-pred))}
(out/"salary_check.json").write_text(json.dumps(result,indent=2,default=float))
print(json.dumps(result,indent=2,default=float))
