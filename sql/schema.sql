PRAGMA foreign_keys = ON;

CREATE TABLE companies (
    company_id   INTEGER PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE
);
CREATE TABLE locations (
    location_id  INTEGER PRIMARY KEY,
    location_raw TEXT NOT NULL UNIQUE,
    state        TEXT CHECK (state IS NULL OR length(state) = 2)
);
CREATE TABLE soc_occupations (
    soc_code     TEXT PRIMARY KEY,
    soc_title    TEXT NOT NULL
);
CREATE TABLE postings (
    job_id           INTEGER PRIMARY KEY,
    company_id       INTEGER NOT NULL REFERENCES companies(company_id),
    location_id      INTEGER NOT NULL REFERENCES locations(location_id),
    title            TEXT NOT NULL,
    title_norm       TEXT NOT NULL,
    description      TEXT NOT NULL,
    experience_level TEXT,
    work_type        TEXT,
    listed_date      TEXT,
    soc_code         TEXT REFERENCES soc_occupations(soc_code)
);
CREATE TABLE salaries (
    job_id     INTEGER PRIMARY KEY REFERENCES postings(job_id),
    min_pay    REAL NOT NULL,
    max_pay    REAL NOT NULL,
    annual_mid REAL NOT NULL,
    pay_period TEXT NOT NULL,
    CHECK (min_pay > 0 AND min_pay <= max_pay)
);
CREATE TABLE skills (
    skill_id   INTEGER PRIMARY KEY,
    skill_name TEXT NOT NULL UNIQUE
);
CREATE TABLE posting_skills (
    job_id   INTEGER NOT NULL REFERENCES postings(job_id),
    skill_id INTEGER NOT NULL REFERENCES skills(skill_id),
    PRIMARY KEY (job_id, skill_id)
);
CREATE TABLE industries (
    industry_id   INTEGER PRIMARY KEY,
    industry_name TEXT NOT NULL
);
CREATE TABLE posting_industries (
    job_id      INTEGER NOT NULL REFERENCES postings(job_id),
    industry_id INTEGER NOT NULL REFERENCES industries(industry_id),
    PRIMARY KEY (job_id, industry_id)
);
CREATE TABLE soc_crosswalk (
    title_norm  TEXT PRIMARY KEY,
    soc_code    TEXT NOT NULL REFERENCES soc_occupations(soc_code),
    match_score REAL NOT NULL CHECK (match_score BETWEEN 0 AND 100),
    method      TEXT NOT NULL CHECK (method IN ('manual','fuzzy'))
);
CREATE TABLE bls_wages (
    soc_code  TEXT NOT NULL REFERENCES soc_occupations(soc_code),
    state     TEXT NOT NULL,
    a_mean    REAL,
    a_median  REAL,
    PRIMARY KEY (soc_code, state)
);
CREATE TABLE cluster_assignments (
    job_id     INTEGER PRIMARY KEY REFERENCES postings(job_id),
    cluster_id INTEGER NOT NULL,
    k          INTEGER NOT NULL
);
