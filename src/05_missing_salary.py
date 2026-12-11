"""Stage 5: how do postings WITH a listed salary differ from those without? (selection-bias check)"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import FIG, OUT, SEED, connect


def cramers_v(tab):
    chi2 = chi2_contingency(tab)[0]
    n = tab.values.sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1)))) if min(tab.shape) > 1 else 0.0


def main():
    con = connect()
    df = pd.read_sql("""SELECT p.job_id, p.company_id, p.experience_level, p.work_type, l.state,
                               length(p.description) AS desc_len, ca.cluster_id,
                               (s.job_id IS NOT NULL) AS has_salary
                        FROM postings p JOIN locations l USING(location_id)
                        LEFT JOIN salaries s USING(job_id)
                        LEFT JOIN cluster_assignments ca USING(job_id)""", con)
    for c in ("experience_level", "work_type", "state"):
        df[c] = df[c].fillna("Unknown")
    df["cluster_id"] = df["cluster_id"].fillna(-1).astype(int).astype(str)
    res = {"n": len(df), "share_with_salary": float(df.has_salary.mean())}

    for c in ("experience_level", "work_type", "cluster_id"):
        tab = pd.crosstab(df[c], df.has_salary)
        chi2, p, _, _ = chi2_contingency(tab)
        res[f"chi2_{c}"] = {"chi2": float(chi2), "p": float(p), "cramers_v": cramers_v(tab)}
    a, b = df.loc[df.has_salary == 1, "desc_len"], df.loc[df.has_salary == 0, "desc_len"]
    u = mannwhitneyu(a, b, alternative="two-sided")
    res["mannwhitney_desc_len"] = {"U": float(u.statistic), "p": float(u.pvalue),
                                   "median_with": float(a.median()), "median_without": float(b.median())}

    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"),
                              ["experience_level", "work_type", "state", "cluster_id"]),
                             ("num", StandardScaler(), ["desc_len"])])
    model = make_pipeline(pre, LogisticRegression(max_iter=1000))
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=df.company_id))
    model.fit(df.iloc[tr], df.iloc[tr].has_salary)
    res["logreg_disclosure_auc"] = float(roc_auc_score(df.iloc[te].has_salary, model.predict_proba(df.iloc[te])[:, 1]))
    (OUT / "missing_salary_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # (4) disclosure rates by cluster and by state
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    cl = df.groupby("cluster_id").has_salary.mean().sort_values()
    cl.plot.barh(ax=ax[0]); ax[0].set_title("Salary disclosure rate by role cluster"); ax[0].set_xlabel("share listing pay")
    cnt = df.state.value_counts(); st = df[df.state.isin(cnt.head(15).index)].groupby("state").has_salary.mean().sort_values()
    st.plot.barh(ax=ax[1]); ax[1].set_title("By state (15 largest)"); ax[1].set_xlabel("share listing pay")
    plt.tight_layout(); plt.savefig(FIG / "4_salary_disclosure_rates.png", dpi=150); plt.close()
    con.close()


if __name__ == "__main__":
    main()
