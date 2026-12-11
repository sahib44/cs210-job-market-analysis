"""Stage 6: salary prediction. Baseline vs Ridge vs Random Forest, with feature-set ablation,
company-grouped hold-out split and GroupKFold CV (reposts/same-company postings never straddle train/test)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from config import FIG, OUT, SEED, connect

import os
N_SKILLS, RIDGE_ALPHA = 150, 3.0
CV_FOLDS = int(os.environ.get('CV_FOLDS', 5))
RF_TREES = int(os.environ.get('RF_TREES', 150))
CATS = ["experience_level", "work_type", "state"]


def load():
    con = connect()
    df = pd.read_sql("""SELECT p.job_id, p.company_id, p.title, p.description, p.experience_level, p.work_type,
                               l.state, s.annual_mid
                        FROM postings p JOIN salaries s USING(job_id) JOIN locations l USING(location_id)""", con)
    sk = pd.read_sql("SELECT ps.job_id, s.skill_name FROM posting_skills ps JOIN skills s USING(skill_id) "
                     "WHERE ps.job_id IN (SELECT job_id FROM salaries)", con)
    con.close()
    top = sk.skill_name.value_counts().head(N_SKILLS).index
    M = pd.crosstab(sk.job_id, sk.skill_name).reindex(columns=top, fill_value=0).clip(upper=1)
    M.columns = ["skill_" + c.replace(" ", "_") for c in M.columns]
    df = df.merge(M, left_on="job_id", right_index=True, how="left")
    skill_cols = list(M.columns)
    df[skill_cols] = df[skill_cols].fillna(0)
    for c in CATS:
        df[c] = df[c].fillna("Unknown")
    df["text"] = df["title"] + " " + df["description"]
    return df, skill_cols


def make_model(kind, feats, skill_cols):
    parts = []
    if feats in ("structured", "both"):
        parts += [("cat", OneHotEncoder(handle_unknown="ignore"), CATS), ("skills", "passthrough", skill_cols)]
    if feats in ("text", "both"):
        if kind == "ridge":
            parts.append(("text", TfidfVectorizer(max_features=20000, stop_words="english", min_df=3, sublinear_tf=True), "text"))
        else:  # random forest needs dense, low-dim text features
            parts.append(("text", Pipeline([("tfidf", TfidfVectorizer(max_features=5000, stop_words="english", min_df=3, sublinear_tf=True)),
                                            ("svd", TruncatedSVD(50, random_state=SEED))]), "text"))
    pre = ColumnTransformer(parts, sparse_threshold=0.3)
    est = Ridge(alpha=RIDGE_ALPHA) if kind == "ridge" else RandomForestRegressor(
        n_estimators=RF_TREES, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    return Pipeline([("pre", pre), ("est", est)])


def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p))


def fit_predict(kind, feats, skill_cols, tr, te):
    """Models are trained on log(salary) and evaluated in dollars."""
    if kind == "baseline":
        m = DummyRegressor(strategy="mean").fit(tr, tr["annual_mid"])
        return m.predict(te), m
    m = make_model(kind, feats, skill_cols).fit(tr, np.log(tr["annual_mid"]))
    return np.exp(m.predict(te)), m


def main():
    """Resumable: each model's results are cached in outputs/salary_cache/. If the time budget (SALARY_TIME_BUDGET s,
    default 240) runs out, just run the script again and it continues where it stopped."""
    import os, time, pickle
    t0 = time.time()
    budget = float(os.environ.get("SALARY_TIME_BUDGET", 240))
    cache = OUT / "salary_cache"; cache.mkdir(exist_ok=True)
    df, skill_cols = load()
    print(f"{len(df)} postings with salary, {df.company_id.nunique()} companies", flush=True)
    tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(df, groups=df.company_id))
    train, test = df.iloc[tr_i], df.iloc[te_i]
    configs = [("baseline", "none")] + [(k, f) for k in ("ridge", "rf") for f in ("structured", "text", "both")]
    rows, preds = [], {}
    for kind, feats in configs:
        f = cache / f"{kind}_{feats}.pkl"
        if not f.exists():
            if time.time() - t0 > budget:
                print("time budget reached; run this script again to continue"); return
            p, _ = fit_predict(kind, feats, skill_cols, train, test)
            cv = []
            for a, b in GroupKFold(CV_FOLDS).split(df, groups=df.company_id):
                pc, _ = fit_predict(kind, feats, skill_cols, df.iloc[a], df.iloc[b])
                cv.append(mean_absolute_error(df.iloc[b]["annual_mid"], pc))
            pickle.dump(dict(p=p, cv=cv), open(f, "wb"))
            print(f"done {kind}/{feats} t={time.time()-t0:.0f}s", flush=True)
        d = pickle.load(open(f, "rb"))
        hold = metrics(test["annual_mid"], d["p"])
        rows.append(dict(model=kind, features=feats, **hold, CV_MAE_mean=np.mean(d["cv"]), CV_MAE_std=np.std(d["cv"])))
        preds[(kind, feats)] = d["p"]
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows).round(3)
    res.to_csv(OUT / "salary_model_results.csv", index=False)

    best = res[(res.model != "baseline") & (res.features == "both")].sort_values("MAE").iloc[0]
    bkey = (best.model, best.features)
    # (5) predicted vs actual
    plt.figure(figsize=(5.5, 5.5))
    plt.hexbin(test["annual_mid"], preds[bkey], gridsize=40, bins="log", cmap="viridis")
    hi = float(np.percentile(test["annual_mid"], 99)); lim = [0, hi]; plt.plot(lim, lim, "r--", lw=1)
    plt.xlim(lim); plt.ylim(lim)  # zoom to the 99th percentile; a few extreme salaries would otherwise squash the plot
    plt.xlabel("actual annual salary ($)"); plt.ylabel("predicted ($)")
    plt.title(f"{best.model} ({best.features}): MAE ${best.MAE:,.0f}, R² {best.R2:.2f}")
    plt.tight_layout(); plt.savefig(FIG / "5_predicted_vs_actual.png", dpi=150); plt.close()
    pd.DataFrame({"job_id": test.job_id, "actual": test.annual_mid, "pred": preds[bkey]}).to_csv(OUT / "holdout_predictions.csv", index=False)

    # interpretable words from a text-only ridge fit
    _, rt = fit_predict("ridge", "text", skill_cols, train, test)
    w = pd.Series(rt.named_steps["est"].coef_, index=rt.named_steps["pre"].get_feature_names_out()).rename(lambda s: s.split("__", 1)[-1])
    pd.concat([w.nlargest(20).rename("coef"), w.nsmallest(20).rename("coef")]).to_csv(OUT / "ridge_text_top_words.csv")

    # (6) feature importance from the random forest (all features), refit on train
    fi = cache / "rf_importance.pkl"
    if not fi.exists():
        if time.time() - t0 > budget:
            print("time budget reached; run this script again to finish the importance plot"); return
        _, rf = fit_predict("rf", "both", skill_cols, train, test)
        names = rf.named_steps["pre"].get_feature_names_out()
        imp = pd.Series(rf.named_steps["est"].feature_importances_, index=[n.split("__", 1)[-1] for n in names])
        pickle.dump(imp, open(fi, "wb"))
    imp = pickle.load(open(fi, "rb")).nlargest(20)
    plt.figure(figsize=(7, 6)); imp.iloc[::-1].plot.barh(); plt.xlabel("importance")
    plt.title("Random forest feature importance (top 20)"); plt.tight_layout()
    plt.savefig(FIG / "6_feature_importance.png", dpi=150); plt.close()
    print("ALL DONE")


if __name__ == "__main__":
    main()
