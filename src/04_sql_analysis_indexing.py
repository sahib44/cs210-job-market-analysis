"""Stage 4: run analytical SQL, make the skill-by-location heatmap, and time queries before/after indexing."""
import re, time, statistics
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from config import FIG, OUT, SQL, connect

INDEXES = {
    "idx_postings_company": "CREATE INDEX idx_postings_company ON postings(company_id)",
    "idx_postings_location": "CREATE INDEX idx_postings_location ON postings(location_id)",
    "idx_postings_title_norm": "CREATE INDEX idx_postings_title_norm ON postings(title_norm)",
    "idx_postings_soc": "CREATE INDEX idx_postings_soc ON postings(soc_code)",
    "idx_ps_skill": "CREATE INDEX idx_ps_skill ON posting_skills(skill_id)",
    "idx_pi_industry": "CREATE INDEX idx_pi_industry ON posting_industries(industry_id)",
    "idx_ca_cluster": "CREATE INDEX idx_ca_cluster ON cluster_assignments(cluster_id)",
    "idx_bls_soc_state": "CREATE INDEX idx_bls_soc_state ON bls_wages(soc_code, state)",
}
BENCH = ["top_skills_by_state", "top_skills_by_industry", "top_skills_by_cluster",
         "company_salary_rank", "skill_salary_premium", "salary_disclosure_by_state"]
REPS = 5


def load_queries():
    parts = re.split(r"^-- name: (\w+)\s*$", (SQL / "analysis_queries.sql").read_text(), flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def timeit(con, q):
    ts = []
    for _ in range(REPS):
        t = time.perf_counter(); con.execute(q).fetchall(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    con = connect()
    Q = load_queries()
    # 1) results of every analytical query
    for name, q in Q.items():
        df = pd.read_sql(q, con)
        df.to_csv(OUT / f"q_{name}.csv", index=False)
        print(f"{name}: {len(df)} rows")

    # 2) timing before / after indexing
    for ix in INDEXES:
        con.execute(f"DROP INDEX IF EXISTS {ix}")
    con.commit()
    before = {n: timeit(con, Q[n]) for n in BENCH}
    for stmt in INDEXES.values():
        con.execute(stmt)
    con.execute("ANALYZE"); con.commit()
    after = {n: timeit(con, Q[n]) for n in BENCH}
    t = pd.DataFrame({"query": BENCH, "before_s": [before[n] for n in BENCH], "after_s": [after[n] for n in BENCH]})
    t["speedup"] = t["before_s"] / t["after_s"]
    t.to_csv(OUT / "index_timings.csv", index=False)
    print(t.round(4).to_string(index=False))
    ax = t.set_index("query")[["before_s", "after_s"]].plot.barh(figsize=(8, 4.5))
    ax.set_xlabel("median seconds"); ax.set_title("Query time before vs. after indexing")
    plt.tight_layout(); plt.savefig(FIG / "7_query_timings.png", dpi=150); plt.close()

    # 3) (2) skill demand by location heatmap: share of each state's postings that mention the skill
    d = pd.read_sql("""SELECT l.state, s.skill_name, COUNT(DISTINCT p.job_id) n
                       FROM postings p JOIN locations l USING(location_id)
                       JOIN posting_skills ps USING(job_id) JOIN skills s USING(skill_id)
                       WHERE l.state IS NOT NULL GROUP BY l.state, s.skill_name""", con)
    tot = pd.read_sql("SELECT l.state, COUNT(*) total FROM postings p JOIN locations l USING(location_id) "
                      "WHERE l.state IS NOT NULL GROUP BY l.state", con).set_index("state")["total"]
    top_states = tot.nlargest(10).index
    top_skills = d.groupby("skill_name")["n"].sum().nlargest(12).index
    h = d[d.state.isin(top_states) & d.skill_name.isin(top_skills)].pivot(index="skill_name", columns="state", values="n").fillna(0)
    h = h.div(tot[h.columns], axis=1)
    plt.figure(figsize=(9, 6)); sns.heatmap(h, annot=True, fmt=".2f", cmap="Blues")
    plt.title("Share of postings mentioning each skill (top states)"); plt.tight_layout()
    plt.savefig(FIG / "2a_skill_demand_by_state.png", dpi=150); plt.close()

    ind = pd.read_sql("""SELECT i.industry_name, s.skill_name, COUNT(DISTINCT pi.job_id) n
                         FROM posting_industries pi JOIN industries i USING(industry_id)
                         JOIN posting_skills ps USING(job_id) JOIN skills s USING(skill_id)
                         GROUP BY i.industry_name, s.skill_name""", con)
    if len(ind):
        itot = pd.read_sql("SELECT i.industry_name, COUNT(*) total FROM posting_industries pi JOIN industries i "
                           "USING(industry_id) GROUP BY i.industry_name", con).set_index("industry_name")["total"]
        ti = itot.nlargest(10).index
        hs = ind[ind.industry_name.isin(ti) & ind.skill_name.isin(top_skills)].pivot(
            index="skill_name", columns="industry_name", values="n").fillna(0)
        hs = hs.div(itot[hs.columns], axis=1)
        plt.figure(figsize=(11, 6)); sns.heatmap(hs, annot=True, fmt=".2f", cmap="Greens")
        plt.title("Share of postings mentioning each skill (top industries)"); plt.xticks(rotation=40, ha="right")
        plt.tight_layout(); plt.savefig(FIG / "2b_skill_demand_by_industry.png", dpi=150); plt.close()
    con.close()


if __name__ == "__main__":
    main()
