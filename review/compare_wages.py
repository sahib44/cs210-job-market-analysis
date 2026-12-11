"""Compare linked wage measures on the identical revised holdout subset."""
import json
import os
from pathlib import Path
import sqlite3
import pandas as pd
from scipy.stats import spearmanr
out=Path(os.environ["EVIDENCE"])
db=sqlite3.connect(Path(os.environ["DB_PATH"]).resolve().as_uri()+"?mode=ro",uri=True)
p=pd.read_csv(out/"review_holdout.csv")
w=pd.read_sql("""select p.job_id,p.soc_code,l.state,b.a_median from postings p
                 join locations l using(location_id) join soc_crosswalk x on x.title_norm=p.title_norm
                 join bls_wages b on b.soc_code=p.soc_code and b.state=l.state
                 where x.match_score>=85""",db)
d=p.merge(w,on=["job_id","state"],validate="one_to_one")
res={"n":len(d),"holdout_n":len(p),"n_soc_state_cells":len(d.groupby(["soc_code","state"])),
     "median_predicted_to_bls_ratio":(d.prediction/d.a_median).median(),
     "median_advertised_to_bls_ratio":(d.actual/d.a_median).median(),
     "prediction_vs_bls_spearman":spearmanr(d.prediction,d.a_median).statistic,
     "actual_vs_bls_spearman":spearmanr(d.actual,d.a_median).statistic,
     "mae_model_vs_advertised":abs(d.prediction-d.actual).mean(),
     "mae_bls_vs_advertised":abs(d.a_median-d.actual).mean()}
(out/"holdout_bls.json").write_text(json.dumps(res,indent=2,default=float))
print(res)
