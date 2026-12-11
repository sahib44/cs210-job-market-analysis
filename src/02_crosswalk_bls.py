"""Stage 2: load BLS OEWS wages and build the title -> SOC crosswalk (manual seed + fuzzy matching).
Place the BLS state file in data/raw/ named bls_oews_state.xlsx (or .csv). Needs columns:
PRIM_STATE, OCC_CODE, OCC_TITLE, O_GROUP, A_MEAN, A_MEDIAN (standard OEWS state file)."""
import re
import pandas as pd
from config import RAW, ROOT, OUT, connect

STOP = {"and", "of", "the", "all", "other", "except", "for", "in", "a"}


def clean(t):
    """lowercase, strip punctuation, singularize plurals ('accountants' -> 'accountant'), drop filler words."""
    toks = re.sub(r"[^a-z0-9 ]", " ", str(t).lower()).split()
    toks = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in toks]
    return " ".join(w for w in toks if w not in STOP)


try:
    from rapidfuzz import process, fuzz
    def best_match(q, choices):
        r = process.extractOne(q, choices, scorer=fuzz.WRatio, score_cutoff=CUTOFF)
        return (r[0], r[1]) if r else (None, 0)
except ImportError:  # fallback so the pipeline still runs; install rapidfuzz for the 'official' run
    import difflib
    _TOK = {}

    def best_match(q, choices):
        qs = set(q.split())
        best, bscore = None, 0.0
        for c in choices:
            cs = _TOK.setdefault(c, set(c.split()))
            if qs and qs <= cs:                       # every word of the posting title appears in the SOC title
                score = 70 + 30 * len(qs) / len(cs)
            elif cs and cs <= qs:                     # every word of the SOC title appears in the posting title
                score = 70 + 30 * len(cs) / len(qs)
            else:
                continue
            if score > bscore:
                best, bscore = c, score
        if best is None:
            m = difflib.get_close_matches(q, choices, n=1, cutoff=0.85)
            if m:
                best, bscore = m[0], 100 * difflib.SequenceMatcher(None, q, m[0]).ratio()
        return (best, bscore) if bscore >= CUTOFF else (None, 0)


CUTOFF = 80
MIN_POSTINGS_FUZZY = 2


def load_bls():
    f = next(RAW.glob("bls_oews_state.*"), None)
    if f is None:
        raise SystemExit("Put the BLS OEWS state file in data/raw/ as bls_oews_state.xlsx or .csv")
    b = pd.read_excel(f) if f.suffix in (".xlsx", ".xls") else pd.read_csv(f)
    b.columns = [c.upper() for c in b.columns]
    if "O_GROUP" in b:
        b = b[b["O_GROUP"].astype(str).str.lower() == "detailed"]
    for c in ("A_MEAN", "A_MEDIAN"):
        b[c] = pd.to_numeric(b[c], errors="coerce")  # '*' and '#' become NaN
    return b.dropna(subset=["A_MEDIAN"])


def main():
    con = connect()
    b = load_bls()
    occ = b[["OCC_CODE", "OCC_TITLE"]].drop_duplicates("OCC_CODE")
    occ.columns = ["soc_code", "soc_title"]
    occ.to_sql("soc_occupations", con, index=False, if_exists="append")
    w = b.rename(columns={"OCC_CODE": "soc_code", "PRIM_STATE": "state", "A_MEAN": "a_mean", "A_MEDIAN": "a_median"})
    w[["soc_code", "state", "a_mean", "a_median"]].drop_duplicates(["soc_code", "state"]).to_sql(
        "bls_wages", con, index=False, if_exists="append")

    titles = pd.read_sql("SELECT title_norm, COUNT(*) n FROM postings GROUP BY title_norm", con)
    valid = set(occ["soc_code"])
    rows = []
    manual = pd.read_csv(ROOT / "data" / "soc_manual.csv")
    manual["title_norm"] = manual["title_norm"].map(clean)
    manual = manual[manual["soc_code"].isin(valid)]
    mset = dict(zip(manual["title_norm"], manual["soc_code"]))
    for t in titles["title_norm"]:
        if clean(t) in mset:
            rows.append((t, mset[clean(t)], 100.0, "manual"))
    done = {r[0] for r in rows}
    # catch-all 'All Other' occupations are excluded from fuzzy matching (they would absorb every generic title)
    soc_clean = {clean(t): c for c, t in zip(occ["soc_code"], occ["soc_title"]) if "all other" not in t.lower()}
    choices = list(soc_clean)
    for t, n in zip(titles["title_norm"], titles["n"]):
        if t in done or n < MIN_POSTINGS_FUZZY or not t:
            continue
        m, score = best_match(clean(t), choices)
        if m:
            rows.append((t, soc_clean[m], float(score), "fuzzy"))
    cw = pd.DataFrame(rows, columns=["title_norm", "soc_code", "match_score", "method"])
    cw.to_sql("soc_crosswalk", con, index=False, if_exists="append")
    con.execute("UPDATE postings SET soc_code = (SELECT soc_code FROM soc_crosswalk x WHERE x.title_norm = postings.title_norm)")
    con.commit()
    cov = con.execute("SELECT COUNT(*), SUM(soc_code IS NOT NULL) FROM postings").fetchone()
    msg = (f"crosswalk rows: {len(cw)} (manual {int((cw.method=='manual').sum())}, fuzzy {int((cw.method=='fuzzy').sum())}); "
           f"postings matched to a SOC code: {cov[1]}/{cov[0]}")
    print(msg)
    (OUT / "crosswalk_summary.txt").write_text(msg)
    con.close()


if __name__ == "__main__":
    main()
