"""Stage 7: sanity-check advertised pay against BLS OEWS wages for the matched occupation and state."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from config import FIG, OUT, connect

MIN_MATCH_SCORE, MIN_GROUP_N = 85, 5


def main():
    con = connect()
    d = pd.read_sql("""SELECT p.job_id, p.soc_code, l.state, s.annual_mid, b.a_median, b.a_mean, x.match_score, x.method
                       FROM postings p JOIN salaries s USING(job_id) JOIN locations l USING(location_id)
                       JOIN soc_crosswalk x ON x.title_norm = p.title_norm
                       JOIN bls_wages b ON b.soc_code = p.soc_code AND b.state = l.state
                       WHERE x.match_score >= ?""", con, params=(MIN_MATCH_SCORE,))
    if d.empty:
        raise SystemExit("No postings matched to BLS (check crosswalk / state codes).")
    d["ratio"] = d["annual_mid"] / d["a_median"]
    g = d.groupby(["soc_code", "state"]).agg(n=("job_id", "size"), adv_median=("annual_mid", "median"),
                                             bls_median=("a_median", "first")).reset_index()
    g = g[g.n >= MIN_GROUP_N]
    res = {"n_postings_compared": int(len(d)), "median_ratio_advertised_to_bls_median": float(d.ratio.median()),
           "spearman_posting_level": float(spearmanr(d.annual_mid, d.a_median)[0]),
           "mae_bls_median_as_predictor": float((d.annual_mid - d.a_median).abs().mean()),
           "n_occupation_state_groups": int(len(g))}
    if len(g) >= 3:
        res["spearman_group_medians"] = float(spearmanr(g.adv_median, g.bls_median)[0])
    (OUT / "bls_comparison.json").write_text(json.dumps(res, indent=2))
    d.groupby("soc_code").ratio.agg(["count", "median"]).sort_values("count", ascending=False).to_csv(OUT / "bls_ratio_by_soc.csv")
    print(json.dumps(res, indent=2))
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(g.bls_median, g.adv_median, s=10 + 4 * g.n, alpha=0.6)
    lim = [min(g.bls_median.min(), g.adv_median.min()), max(g.bls_median.max(), g.adv_median.max())]
    plt.plot(lim, lim, "r--", lw=1); plt.xlabel("BLS median annual wage ($)"); plt.ylabel("advertised median ($)")
    plt.title("Advertised vs. BLS (occupation x state)"); plt.tight_layout()
    plt.savefig(FIG / "8_bls_comparison.png", dpi=150); plt.close()
    con.close()


if __name__ == "__main__":
    main()
