"""SYNTHETIC data in the Kaggle/BLS layout, ONLY to smoke-test the pipeline (never use for results).
  RAW_DIR=data/demo_raw python src/make_demo_data.py"""
import numpy as np, pandas as pd
from config import RAW

rng = np.random.RandomState(0)
ROLES = {  # title variants, soc, base salary, skills, filler
    "data analyst": (["Data Analyst", "Data Analyst II", "Business Data Analyst"], "15-2051", 85000,
                     ["sql", "python", "excel", "tableau", "power bi", "statistics", "data visualization"]),
    "software engineer": (["Software Engineer", "Senior Software Engineer", "Software Developer"], "15-1252", 125000,
                          ["python", "java", "javascript", "react", "aws", "docker", "git", "kubernetes"]),
    "registered nurse": (["Registered Nurse", "RN - Medical Surgical"], "29-1141", 80000,
                         ["patient care", "electronic health records", "medication administration", "cpr", "hipaa"]),
    "accountant": (["Accountant", "Staff Accountant", "Senior Accountant"], "13-2011", 70000,
                   ["accounting", "gaap", "quickbooks", "excel", "accounts payable", "financial reporting"]),
    "project manager": (["Project Manager", "IT Project Manager"], "13-1082", 100000,
                        ["project management", "agile", "scrum", "jira", "budgeting", "leadership"]),
    "sales representative": (["Sales Representative", "Inside Sales Representative"], "41-4012", 60000,
                             ["sales", "crm", "salesforce", "negotiation", "cold calling", "lead generation"]),
}
STATES = ["NJ", "NY", "CA", "TX", "FL", "IL", "WA", "MA"]
CITY = {s: f"City{i}, {s}" for i, s in enumerate(STATES)}
FILL = ["We are a growing team looking for a motivated person.", "You will collaborate with cross-functional partners.",
        "Strong communication and teamwork skills are required.", "Benefits include health insurance and paid time off.",
        "The ideal candidate is detail oriented and works well independently.", "This is an on-site role with flexible hours."]
LEVELS = ["Entry level", "Associate", "Mid-Senior level", "Director"]
rows = []
for i in range(4500):
    key = rng.choice(list(ROLES)); titles, soc, base, skills = ROLES[key]
    st = rng.choice(STATES); lvl = rng.choice(LEVELS, p=[.3, .3, .3, .1])
    sal = base * (1 + 0.15 * LEVELS.index(lvl)) * (1.1 if st in ("CA", "NY", "WA") else 1) * np.exp(rng.normal(0, .08))
    sk = list(rng.choice(skills, size=rng.randint(3, 6), replace=False))
    desc = " ".join(list(rng.choice(FILL, 3)) + [f"Experience with {s} is required." for s in sk])
    has = rng.rand() < (0.25 + 0.1 * LEVELS.index(lvl) / 3)
    if has:
        desc += f" The pay range is ${int(sal*.9):,} to ${int(sal*1.1):,} per year."  # must be stripped
    period = rng.choice(["YEARLY", "HOURLY"], p=[.75, .25])
    f = 1 if period == "YEARLY" else 1 / 2080
    rows.append(dict(job_id=100000 + i, company_name=f"Company {rng.randint(0, 150)}", title=rng.choice(titles),
                     description=desc, location=CITY[st], formatted_experience_level=lvl, formatted_work_type="Full-time",
                     work_type="FULL_TIME", listed_time=1.69e12 + rng.randint(0, 3e10), pay_period=period if has else None,
                     min_salary=sal * .9 * f if has else None, max_salary=sal * 1.1 * f if has else None,
                     med_salary=None, currency="USD" if has else None))
df = pd.DataFrame(rows)
df = pd.concat([df, df.sample(100, random_state=1).assign(job_id=lambda d: d.job_id + 900000)])  # reposts
(RAW / "jobs").mkdir(parents=True, exist_ok=True); (RAW / "mappings").mkdir(parents=True, exist_ok=True)
df.to_csv(RAW / "postings.csv", index=False)
inds = pd.DataFrame({"industry_id": [1, 2, 3], "industry_name": ["Technology", "Healthcare", "Finance"]})
inds.to_csv(RAW / "mappings" / "industries.csv", index=False)
role_ind = {"registered nurse": 2, "accountant": 3}
pd.DataFrame({"job_id": df.job_id, "industry_id": [role_ind.get(k, 1) for k in
              df.title.map(lambda t: next(k for k, v in ROLES.items() if t in v[0]))]}).to_csv(RAW / "jobs" / "job_industries.csv", index=False)
b = []
for k, (t, soc, base, s) in ROLES.items():
    for st in STATES:
        m = base * rng.uniform(.9, 1.1)
        b.append(dict(PRIM_STATE=st, OCC_CODE=soc, OCC_TITLE=t[0], O_GROUP="detailed", A_MEAN=m * 1.05, A_MEDIAN=m))
b.append(dict(PRIM_STATE="NJ", OCC_CODE="11-1011", OCC_TITLE="Chief Executives", O_GROUP="detailed", A_MEAN="*", A_MEDIAN="#"))
pd.DataFrame(b).to_csv(RAW / "bls_oews_state.csv", index=False)
print("demo data written to", RAW)
