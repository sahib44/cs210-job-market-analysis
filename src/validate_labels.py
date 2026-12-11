"""Hand-validation helper for the two steps the proposal promises to check manually.
  python validate_labels.py make   -> writes outputs/skill_validation_sample.csv and outputs/soc_validation_sample.csv
  (fill 'true_skills' with comma-separated skills you see in the text; fill 'correct' with 1/0)
  python validate_labels.py eval   -> prints skill precision/recall and SOC match accuracy"""
import sys
import pandas as pd
from config import OUT, SEED, connect

N = 100


def make():
    con = connect()
    p = pd.read_sql("SELECT job_id, title, substr(description,1,2500) AS description FROM postings", con).sample(N, random_state=SEED)
    sk = pd.read_sql("SELECT ps.job_id, s.skill_name FROM posting_skills ps JOIN skills s USING(skill_id)", con)
    det = sk.groupby("job_id").skill_name.apply(lambda x: ", ".join(sorted(x)))
    p["detected_skills"] = p.job_id.map(det).fillna("")
    p["true_skills"] = ""
    p.to_csv(OUT / "skill_validation_sample.csv", index=False)
    x = pd.read_sql("SELECT x.title_norm, x.soc_code, o.soc_title, x.match_score, x.method FROM soc_crosswalk x "
                    "JOIN soc_occupations o USING(soc_code)", con)
    x.sample(min(N, len(x)), random_state=SEED).assign(correct="").to_csv(OUT / "soc_validation_sample.csv", index=False)
    print("wrote sample files in outputs/")


def ev():
    s = pd.read_csv(OUT / "skill_validation_sample.csv").fillna("")
    s = s[s.true_skills != ""]
    tp = fp = fn = 0
    for d, t in zip(s.detected_skills, s.true_skills):
        D = {a.strip() for a in d.split(",") if a.strip()}; T = {a.strip() for a in t.split(",") if a.strip()}
        tp += len(D & T); fp += len(D - T); fn += len(T - D)
    if tp + fp and tp + fn:
        print(f"skills: precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f} on {len(s)} labeled postings")
    c = pd.read_csv(OUT / "soc_validation_sample.csv")
    c = c[c.correct.notna() & (c.correct.astype(str) != "")]
    if len(c):
        print(f"SOC crosswalk accuracy: {c.correct.astype(float).mean():.3f} on {len(c)} labeled titles")
        print(c.groupby("method").correct.apply(lambda v: v.astype(float).mean()).round(3).to_string())


if __name__ == "__main__":
    make() if len(sys.argv) > 1 and sys.argv[1] == "make" else ev()
