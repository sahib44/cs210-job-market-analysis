"""Profile raw fields, the final ETL population, and cumulative OEWS matching coverage."""
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import sqlite3
from pathlib import Path
import pandas as pd

out = Path(os.environ["EVIDENCE"])
out.mkdir(parents=True, exist_ok=True)
raw = Path(os.environ["RAW_DIR"])
db = sqlite3.connect(Path(os.environ["DB_PATH"]).resolve().as_uri() + "?mode=ro", uri=True)
fields = ["job_id", "min_salary", "max_salary", "med_salary", "currency", "pay_period",
          "original_listed_time", "listed_time"]
p = pd.read_csv(raw / "postings.csv", usecols=fields)
p["disclosed"] = p[["min_salary","max_salary","med_salary"]].notna().any(axis=1)
reasons = pd.Series("usable", index=p.index)
mn = p.min_salary.fillna(p.med_salary)
mx = p.max_salary.fillna(p.med_salary)
factor = p.pay_period.map({"HOURLY":2080,"WEEKLY":52,"BIWEEKLY":26,"MONTHLY":12,"YEARLY":1})
for reason, mask in [
    ("no salary field", ~p.disclosed),
    ("non-USD", p.currency.fillna("USD") != "USD"),
    ("unknown period", factor.isna()),
    ("incomplete endpoints", mn.isna() | mx.isna()),
    ("nonpositive endpoint", (mn <= 0) | (mx <= 0)),
    ("annual midpoint outside bounds", ~((mn+mx)*factor/2).between(15000,1000000))
]:
    reasons.loc[(reasons=="usable") & mask] = reason
kept = set(row[0] for row in db.execute("select job_id from postings"))
usable = set(row[0] for row in db.execute("select job_id from salaries"))
k = p.job_id.isin(kept)
assert usable == set(p.loc[k & (reasons=="usable"),"job_id"])
joins = [
    ("usable", "from salaries s join postings p using(job_id)"),
    ("usable with SOC", "join soc_crosswalk x on x.title_norm=p.title_norm"),
    ("score at least 85", "and x.match_score>=85"),
    ("state parsed", "join locations l on l.location_id=p.location_id and l.state is not null"),
    ("OEWS state median", "join bls_wages b on b.soc_code=p.soc_code and b.state=l.state")
]
coverage = {}; query = "select count(*) "
for label, clause in joins:
    query += " "+clause
    coverage[label] = db.execute(query).fetchone()[0]
book = pd.read_excel(raw/"bls_oews_state.xlsx",usecols=["O_GROUP","A_MEDIAN"])
detail = book[book.O_GROUP=="detailed"]
manifest = {}
for f in [Path(os.environ["LINKEDIN_ARCHIVE"]), raw/"bls_oews_state.xlsx",
          raw/"postings.csv", raw/"jobs/job_industries.csv",raw/"mappings/industries.csv"]:
    with f.open("rb") as handle:
        manifest[f.name] = {"bytes":f.stat().st_size,"sha256":hashlib.file_digest(handle,"sha256").hexdigest()}
versions = {name:metadata.version(name) for name in
            ["numpy","pandas","scipy","scikit-learn","matplotlib","seaborn","openpyxl"]}
res = {"files":manifest, "versions":versions, "python":platform.python_version(),"sqlite":sqlite3.sqlite_version,
       "raw":len(p),"unique_ids":p.job_id.nunique(),"raw_disclosed":int(p.disclosed.sum()),
       "retained":int(k.sum()),"retained_disclosed":int(p.loc[k,"disclosed"].sum()),
       "retained_reasons":reasons[k].value_counts().to_dict(),
       "reversed_endpoints_retained":int((k & (mn>mx)).sum()),
       "unknown_currency_disclosed_retained":int((k & p.disclosed & p.currency.isna()).sum()),
       "state_parsed":db.execute("select count(*) from postings join locations using(location_id) where state is not null").fetchone()[0],
       "oe_ws_rows":len(book),"detailed_rows":len(detail),"detailed_median_markers":detail.A_MEDIAN.astype(str).value_counts().reindex(["*","#"], fill_value=0).to_dict(),
       "bls_attrition":coverage,"foreign_key_violations":len(db.execute("pragma foreign_key_check").fetchall()),
       "dates":{c:pd.to_datetime(p[c],unit="ms").dt.to_period("M").astype(str).value_counts().to_dict() for c in fields[-2:]}}
(out/"input_audit.json").write_text(json.dumps(res,indent=2,default=int))
print(json.dumps(res,indent=2,default=int))

shares = pd.read_sql(Path(__file__).with_name("skill_shares.sql").read_text(), db)
shares.to_csv(out/"skill_shares_by_industry.csv", index=False)
