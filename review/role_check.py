"""Paired title ablation, conditional on the baseline choice k=60."""
import json
import os
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import Normalizer

out = Path(os.environ["EVIDENCE"])
db = sqlite3.connect(Path(os.environ["DB_PATH"]).resolve().as_uri()+"?mode=ro", uri=True)
rng = np.random.RandomState(42)
ids = [x[0] for x in db.execute("select job_id from postings order by job_id")]
sample = set(rng.choice(ids, min(len(ids),20000),replace=False))
sql = "select job_id,title,title_norm,description from postings order by job_id"
def chunks():
    return pd.read_sql(sql, db, chunksize=4000)
fit = pd.concat([x[x.job_id.isin(sample)] for x in chunks()])
ix = rng.choice(len(fit),min(5000,len(fit)),replace=False)
metrics = {}; assignments = {}
for mode in ["title_description","description"]:
    def corpus(frame):
        return frame.description if mode=="description" else frame.title+" "+frame.description
    tf = TfidfVectorizer(stop_words="english",max_features=20000,min_df=5,max_df=0.5,sublinear_tf=True)
    svd = TruncatedSVD(n_components=100,random_state=42)
    norm = Normalizer()
    z = norm.fit_transform(svd.fit_transform(tf.fit_transform(corpus(fit))))
    km = KMeans(60,n_init=5,random_state=42).fit(z)
    frames = []
    for f in chunks():
        v = norm.transform(svd.transform(tf.transform(corpus(f))))
        dist = km.transform(v)
        frames.append(f[["job_id","title","title_norm"]].assign(cluster=dist.argmin(axis=1),distance=dist.min(axis=1)))
    frame = pd.concat(frames,ignore_index=True)
    top = frame.title_norm.value_counts().head(30).index
    subset = frame[frame.title_norm.isin(top)]
    metrics[mode] = {"silhouette":float(silhouette_score(z[ix],km.labels_[ix])),
                     "title_ari":adjusted_rand_score(subset.title_norm,subset.cluster),
                     "title_ari_n":len(subset),"assigned":len(frame),"fit_n":len(fit),"k":60}
    terms = tf.get_feature_names_out()
    centers = km.cluster_centers_ @ svd.components_
    examples = []
    for c,g in frame.groupby("cluster"):
        nearest = g.nsmallest(3,"distance")
        examples.append({"cluster":c,"n":len(g),"terms":", ".join(terms[np.argsort(-centers[c])[:10]]),
                         "nearest_job_ids":", ".join(nearest.job_id.astype(str)),
                         "nearest_titles":" | ".join(nearest.title.str.replace(r"\S+@\S+","[redacted]",regex=True))})
    pd.DataFrame(examples).to_csv(out/(mode+"_clusters.csv"),index=False)
    assignments[mode] = frame.cluster.to_numpy()
    if mode=="description":
        for dimension,query in {
            "state":"select job_id,state from postings join locations using(location_id) where state is not null",
            "industry":"select distinct job_id,industry_name as industry from posting_industries join industries using(industry_id)"
        }.items():
            joined = frame[["job_id","cluster"]].merge(pd.read_sql(query,db),on="job_id")
            freq = joined.groupby([dimension,"cluster"]).size().rename("n").reset_index()
            freq["denominator"] = freq.groupby(dimension).n.transform("sum")
            freq["share"] = freq.n/freq.denominator
            freq.sort_values([dimension,"n"],ascending=[True,False]).to_csv(out/("role_share_by_"+dimension+".csv"),index=False)
    print(mode, metrics[mode],flush=True)
metrics["paired_assignment_ari"] = adjusted_rand_score(*assignments.values())
(out/"role_check.json").write_text(json.dumps(metrics,indent=2))
