"""Build blinded review sheets. Gold labels require independent human judgment."""
import os
import sqlite3
from pathlib import Path
import pandas as pd
from scipy.stats import chi2_contingency
import numpy as np

db=sqlite3.connect(Path(os.environ["DB_PATH"]).resolve().as_uri()+"?mode=ro",uri=True)
out=Path(os.environ["EVIDENCE"])
p=pd.read_sql("select job_id,title from postings order by job_id",db).sample(100,random_state=42)
p[["job_id"]].assign(reviewed="",gold_skills="",reviewer="",notes="").to_csv(out/"human_skill_sample.csv",index=False)
x=pd.read_sql("""select x.title_norm,x.method,x.soc_code,o.soc_title from soc_crosswalk x
                 join soc_occupations o using(soc_code) order by title_norm""",db).sample(100,random_state=42)
x[["title_norm"]].assign(reviewed="",gold_soc="",reviewer="",notes="").to_csv(out/"human_soc_sample.csv",index=False)
x.to_csv(out/"soc_answer_key.csv",index=False)
q=pd.read_sql("""select p.job_id,coalesce(p.experience_level,'Unknown') experience,
                 coalesce(l.state,'Unknown') state,ca.cluster_id,
                 (s.job_id is not null) usable from postings p join locations l using(location_id)
                 left join salaries s using(job_id) join cluster_assignments ca using(job_id)""",db)
raw=pd.read_csv(Path(os.environ["RAW_DIR"])/"postings.csv",usecols=["job_id","min_salary","med_salary","max_salary"])
raw["disclosed"]=raw[["min_salary","med_salary","max_salary"]].notna().any(axis=1)
q=q.merge(raw[["job_id","disclosed"]],on="job_id",validate="one_to_one")
for col in ["experience","state","cluster_id"]:
    tab=q.groupby(col).agg(n=("job_id","size"),disclosed=("disclosed","sum"),usable=("usable","sum"))
    tab["disclosure_rate"]=tab.disclosed/tab.n
    tab["usable_rate"]=tab.usable/tab.n
    tab.to_csv(out/("pay_rates_by_"+col+".csv"))
tbl=pd.crosstab(q.experience,q.disclosed)
chi,pvalue,df,_=chi2_contingency(tbl)
print("True disclosure vs experience on retained rows:",chi,pvalue,df,np.sqrt(chi/len(q)))
