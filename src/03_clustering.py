"""Stage 3: discover role types from posting TEXT only (TF-IDF -> SVD -> k-means; NMF for comparison)."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from config import FIG, OUT, SEED, connect

K_RANGE = [6, 10, 14, 18, 22, 26, 30, 40, 50, 60]
TOP_TITLES = 30


def main():
    """Fit on a random sample (CLUSTER_FIT_N, default 20000) to fit in modest RAM, then assign ALL postings in chunks."""
    con = connect()
    n_total = con.execute("SELECT COUNT(*) FROM postings").fetchone()[0]
    fit_n = min(int(os.environ.get("CLUSTER_FIT_N", 20000)), n_total)
    ids = [r[0] for r in con.execute("SELECT job_id FROM postings")]
    rng = np.random.RandomState(SEED)
    sample_ids = set(rng.choice(ids, size=fit_n, replace=False).tolist())
    del ids
    samp = pd.concat([c[c.job_id.isin(sample_ids)] for c in
                      pd.read_sql("SELECT job_id, title, description FROM postings", con, chunksize=10000)])
    text = samp["title"] + " " + samp["description"]
    tfidf = TfidfVectorizer(stop_words="english", max_features=20000, min_df=5, max_df=0.5, sublinear_tf=True)
    X = tfidf.fit_transform(text)
    terms = np.array(tfidf.get_feature_names_out())
    svd = TruncatedSVD(n_components=min(100, X.shape[1] - 1), random_state=SEED)
    norm = Normalizer()
    Z = norm.fit_transform(svd.fit_transform(X))
    print(f"fit on {len(samp)} of {n_total} postings; tfidf {X.shape}", flush=True)

    # choose k by silhouette (on a sample for speed)
    idx = rng.choice(len(samp), size=min(5000, len(samp)), replace=False)
    sil = {}
    for k in K_RANGE:
        labels = KMeans(k, n_init=3, random_state=SEED).fit_predict(Z)
        sil[k] = silhouette_score(Z[idx], labels[idx])
        print(f"k={k} silhouette={sil[k]:.3f}", flush=True)
    best_k = max(sil, key=sil.get)
    km = KMeans(best_k, n_init=5, random_state=SEED).fit(Z)
    samp["cluster_id"] = km.labels_

    # assign every posting to its nearest cluster, chunk by chunk
    parts = []
    for ch in pd.read_sql("SELECT job_id, title, title_norm, description, soc_code FROM postings", con, chunksize=10000):
        Zc = norm.transform(svd.transform(tfidf.transform(ch["title"] + " " + ch["description"])))
        parts.append(ch[["job_id", "title_norm", "soc_code"]].assign(cluster_id=km.predict(Zc)))
    df = pd.concat(parts, ignore_index=True)
    print("assigned all postings", flush=True)

    # (3) silhouette vs k
    plt.figure(figsize=(6, 4)); plt.plot(list(sil), list(sil.values()), marker="o")
    plt.axvline(best_k, ls="--", c="gray"); plt.xlabel("k"); plt.ylabel("silhouette")
    plt.title("Silhouette score vs. k"); plt.tight_layout(); plt.savefig(FIG / "3_silhouette_vs_k.png", dpi=150); plt.close()

    # cluster descriptions (top terms) and NMF comparison
    centers_terms = km.cluster_centers_ @ svd.components_
    rows = [(c, ", ".join(terms[np.argsort(-centers_terms[c])[:10]]),
             int((df.cluster_id == c).sum())) for c in range(best_k)]
    pd.DataFrame(rows, columns=["cluster_id", "top_terms", "n_postings"]).to_csv(OUT / "cluster_terms.csv", index=False)
    nmf = NMF(n_components=best_k, init="nndsvd", max_iter=300, random_state=SEED)
    W = nmf.fit_transform(X)
    pd.DataFrame([(t, ", ".join(terms[np.argsort(-nmf.components_[t])[:10]])) for t in range(best_k)],
                 columns=["topic", "top_terms"]).to_csv(OUT / "nmf_topics.csv", index=False)

    # agreement with title groups: top-N normalized titles, and SOC major group
    top = df["title_norm"].value_counts().head(TOP_TITLES).index
    m = df["title_norm"].isin(top)
    metrics = {"best_k": int(best_k), "silhouette_by_k": {int(k): float(v) for k, v in sil.items()},
               "ARI_vs_top_titles": float(adjusted_rand_score(df.loc[m, "title_norm"], df.loc[m, "cluster_id"])),
               "n_postings_in_top_titles": int(m.sum()),
               "ARI_nmf_vs_kmeans_on_fit_sample": float(adjusted_rand_score(samp["cluster_id"], W.argmax(axis=1))),
               "n_fit_sample": int(len(samp)), "n_assigned": int(len(df))}
    s = df["soc_code"].notna()
    if s.sum() > 50:
        metrics["ARI_vs_soc_major_group"] = float(adjusted_rand_score(df.loc[s, "soc_code"].str[:2], df.loc[s, "cluster_id"]))
    (OUT / "cluster_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "silhouette_by_k"}, indent=2))

    # save assignments to DB
    con.execute("DELETE FROM cluster_assignments")
    out = df[["job_id", "cluster_id"]].assign(k=best_k)
    out.to_sql("cluster_assignments", con, index=False, if_exists="append")
    con.commit()

    # (1) top skills per cluster
    sk = pd.read_sql("SELECT ps.job_id, s.skill_name FROM posting_skills ps JOIN skills s USING(skill_id)", con)
    sk = sk.merge(df[["job_id", "cluster_id"]], on="job_id")
    share = sk.groupby(["cluster_id", "skill_name"]).size().rename("n").reset_index()
    share["share"] = share["n"] / share["cluster_id"].map(df["cluster_id"].value_counts())
    order = df["cluster_id"].value_counts().index[:8]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, c in zip(axes.ravel(), order):
        t = share[share.cluster_id == c].nlargest(6, "share").iloc[::-1]
        ax.barh(t["skill_name"], t["share"]); ax.set_title(f"cluster {c}: " + rows[c][1].split(", ")[0], fontsize=9)
        ax.set_xlabel("share of postings")
    for ax in axes.ravel()[len(order):]:
        ax.axis("off")
    plt.suptitle("Top skills per text cluster"); plt.tight_layout()
    plt.savefig(FIG / "1_top_skills_per_cluster.png", dpi=150); plt.close()
    con.close()


if __name__ == "__main__":
    main()
