"""Stage 1: profile raw LinkedIn data, clean it, and load the relational SQLite database.
Inputs (Kaggle 'LinkedIn Job Postings 2023-2024'), placed under data/raw/:
  postings.csv, jobs/job_industries.csv (optional), mappings/industries.csv (optional)"""
import re, hashlib
import numpy as np, pandas as pd
from config import RAW, DB, SQL, OUT, connect
from skills_list import SKILLS, extract_skills

ANNUAL = {"HOURLY": 2080, "WEEKLY": 52, "BIWEEKLY": 26, "MONTHLY": 12, "YEARLY": 1}
MIN_ANNUAL, MAX_ANNUAL = 15_000, 1_000_000
CHUNK = 5000
SAL_SENT = re.compile(r"\$\s?\d|salary|pay range|pay rate|compensation range|per hour|/\s?hr|per year|hourly rate", re.I)
LEVELS = r"\b(i|ii|iii|iv|v|sr|jr|senior|junior|lead|principal|staff|entry level|intern)\b"


def norm_title(t):
    t = re.sub(r"[^a-z0-9 ]", " ", str(t).lower())
    t = re.sub(LEVELS, " ", t)
    return re.sub(r"\s+", " ", t).strip()


def strip_salary_text(desc):
    """Remove sentences/lines that mention pay so models cannot read the answer."""
    parts = re.split(r"(?<=[\.\n!])\s+|\n", str(desc))
    return " ".join(p for p in parts if p and not SAL_SENT.search(p)).strip()


def main():
    """Streams postings.csv in chunks so the 500 MB file fits in little RAM."""
    import hashlib, time
    t0 = time.time()
    if DB.exists():
        DB.unlink()
    con = connect()
    con.executescript((SQL / "schema.sql").read_text())

    sk = pd.DataFrame({"skill_id": np.arange(1, len(SKILLS) + 1), "skill_name": SKILLS})
    sk.to_sql("skills", con, index=False, if_exists="append")
    sid = dict(zip(sk["skill_name"], sk["skill_id"]))

    want = ["job_id", "company_name", "title", "description", "location", "formatted_experience_level",
            "work_type", "formatted_work_type", "listed_time", "pay_period", "min_salary", "max_salary",
            "med_salary", "currency"]
    have = pd.read_csv(RAW / "postings.csv", nrows=0).columns
    reader = pd.read_csv(RAW / "postings.csv", usecols=[c for c in want if c in have],
                         chunksize=CHUNK, low_memory=False)
    comp_ids, loc_ids, seen_key, seen_id = {}, {}, set(), set()
    n_raw = n_clean = n_kept = n_sal = n_ps = 0
    null_sum, kept_ids = None, []

    for ci, raw in enumerate(reader):
        raw = raw.reindex(columns=want)
        n_raw += len(raw)
        ns = raw.isna().sum()
        null_sum = ns if null_sum is None else null_sum + ns
        raw.drop(columns=["description"]).to_sql("stg_postings", con, index=False, if_exists="append")

        df = raw
        df["title"] = df["title"].fillna("").astype(str).str.strip()
        df = df[(df["title"] != "") & df["description"].notna()].copy()
        df["description"] = df["description"].map(strip_salary_text)
        df = df[df["description"].str.len() >= 50].copy()
        n_clean += len(df)
        df["title_norm"] = df["title"].map(norm_title)
        df["company_name"] = df["company_name"].fillna("UNKNOWN").astype(str)
        keys = (df["company_name"] + "|" + df["title_norm"] + "|" +
                df["description"].str[:500].map(lambda x: hashlib.md5(x.encode()).hexdigest()))
        keep = []
        for jid, k in zip(df["job_id"], keys):
            ok = (k not in seen_key) and (jid not in seen_id)
            seen_key.add(k); seen_id.add(jid); keep.append(ok)
        df = df[keep].copy()
        if df.empty:
            continue
        n_kept += len(df)

        df["experience_level"] = df["formatted_experience_level"]
        df["work_type"] = df["formatted_work_type"].fillna(df["work_type"])
        lt = pd.to_numeric(df["listed_time"], errors="coerce")
        df["listed_date"] = pd.to_datetime(lt, unit="ms", errors="coerce").dt.strftime("%Y-%m-%d")
        df["location"] = df["location"].fillna("Unknown").astype(str)

        new_c = [c for c in df["company_name"].unique() if c not in comp_ids]
        for c in new_c:
            comp_ids[c] = len(comp_ids) + 1
        if new_c:
            pd.DataFrame({"company_id": [comp_ids[c] for c in new_c], "name": new_c}).to_sql(
                "companies", con, index=False, if_exists="append")
        new_l = [l for l in df["location"].unique() if l not in loc_ids]
        for l in new_l:
            loc_ids[l] = len(loc_ids) + 1
        if new_l:
            st = pd.Series(new_l).str.extract(r",\s*([A-Z]{2})\s*$")[0]
            pd.DataFrame({"location_id": [loc_ids[l] for l in new_l], "location_raw": new_l, "state": st}).to_sql(
                "locations", con, index=False, if_exists="append")
        df["company_id"] = df["company_name"].map(comp_ids)
        df["location_id"] = df["location"].map(loc_ids)
        df[["job_id", "company_id", "location_id", "title", "title_norm", "description",
            "experience_level", "work_type", "listed_date"]].to_sql("postings", con, index=False, if_exists="append")
        kept_ids.extend(df["job_id"].tolist())

        # salaries -> annual midpoint
        s = df[["job_id", "pay_period", "min_salary", "max_salary", "med_salary", "currency"]].copy()
        s = s[s["currency"].fillna("USD") == "USD"]
        s["mn"] = s["min_salary"].fillna(s["med_salary"])
        s["mx"] = s["max_salary"].fillna(s["med_salary"])
        s["pay_period"] = s["pay_period"].astype(str).str.upper()
        s = s[s["pay_period"].isin(ANNUAL) & s["mn"].notna() & s["mx"].notna()].copy()
        mult = s["pay_period"].map(ANNUAL)
        lo, hi = s[["mn", "mx"]].min(axis=1) * mult, s[["mn", "mx"]].max(axis=1) * mult
        s["min_pay"], s["max_pay"], s["annual_mid"] = lo, hi, (lo + hi) / 2
        s = s[s["annual_mid"].between(MIN_ANNUAL, MAX_ANNUAL) & (s["min_pay"] > 0)]
        s[["job_id", "min_pay", "max_pay", "annual_mid", "pay_period"]].to_sql("salaries", con, index=False, if_exists="append")
        n_sal += len(s)

        rows = [(j, sid[k]) for j, d in zip(df["job_id"], df["description"] + " " + df["title"]) for k in extract_skills(d)]
        ps = pd.DataFrame(rows, columns=["job_id", "skill_id"]).drop_duplicates()
        ps.to_sql("posting_skills", con, index=False, if_exists="append")
        n_ps += len(ps)
        con.commit()
        print(f"chunk {ci}: raw={n_raw} kept={n_kept} salaries={n_sal} t={time.time()-t0:.0f}s", flush=True)

    prof = [f"raw rows: {n_raw}", "null rate per column:", (null_sum / n_raw).round(3).to_string(),
            f"after basic cleaning (title/description present, len>=50): {n_clean}",
            f"after dedup (reposts removed): {n_kept}",
            f"postings with usable salary: {n_sal} ({n_sal/max(n_kept,1):.1%})",
            f"posting_skills rows: {n_ps}"]

    # industries (optional files)
    f_ji, f_ind = RAW / "jobs" / "job_industries.csv", RAW / "mappings" / "industries.csv"
    if f_ji.exists() and f_ind.exists():
        ind = pd.read_csv(f_ind)[["industry_id", "industry_name"]].dropna().drop_duplicates("industry_id")
        ji = pd.read_csv(f_ji)[["job_id", "industry_id"]].drop_duplicates()
        ji = ji[ji["job_id"].isin(set(kept_ids)) & ji["industry_id"].isin(ind["industry_id"])]
        ind.to_sql("industries", con, index=False, if_exists="append")
        ji.to_sql("posting_industries", con, index=False, if_exists="append")
        prof.append(f"posting_industries rows: {len(ji)}")

    con.commit()
    (OUT / "profile.txt").write_text("\n".join(prof))
    print("\n".join(prof))
    con.close()


if __name__ == "__main__":
    main()
