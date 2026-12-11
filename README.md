# What do job postings reveal about skill demand, role types, and salaries?

Rutgers CS210 · MD Sahib and Nidhi Patel. The project joins LinkedIn job postings to occupational wage estimates in SQLite, measures skill demand, groups descriptions into role types, and evaluates how accurately salaries can be predicted for unseen employers.

## Run the project

Use Linux or WSL with Bash and Python 3.12. The verified environment used Python 3.12.16 and SQLite 3.53.1. From this directory:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash review/reproduce.sh /absolute/path/archive.zip /absolute/path/state_M2024_dl.xlsx /absolute/path/new-run
```

Replace the paths with your local downloads and an unused run directory outside the checkout. Its parent must exist. Download the [LinkedIn postings archive](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) and the [BLS May 2024 state OEWS workbook](https://www.bls.gov/oes/tables.htm). The driver verifies both checksums, selects three CSV files, and calls the seven-stage baseline entry point, `python src/run_all.py`. It then runs the independent checks, writing the database, individual predictions and validation samples to the local run directory. Use the pinned environment without rapidfuzz to reproduce the fallback title matcher.

## Project map

| Path | Purpose |
|---|---|
| src/ | Baseline ETL, occupation mapping, clustering, disclosure analysis and salary experiments |
| sql/ | SQLite schema and eight analytical queries |
| data/soc_manual.csv | Baseline title-to-occupation seed mappings |
| review/ | Real-data reproduction, paired clustering and employer-held-out salary evaluation |
| results/ | Selected aggregate measurements, versions, source checksums and numerical reference hashes |

## Findings

- Cleaning and deduplication retained 104,206 of 123,849 postings. Among those retained, 32,448 disclosed some pay and 31,975 supplied usable annualized pay.
- Description-only clustering produced a 3,122-posting nursing group and a 3,270-posting group dominated by equal-opportunity wording. Its silhouette was 0.086 at 60 clusters, so a cluster cannot automatically be interpreted as an occupation.
- Training-company cross-validation selected ridge regression with structured and text features. On 6,779 held-out postings across 2,031 employers, mean absolute error was $24,494, compared with $43,949 for the training-mean baseline. These errors describe postings with usable salaries.
- The baseline wage comparison linked 3,190 postings to a state and occupation median. Coverage is selective, and advertised salaries and survey wages measure different things. The data are concentrated in April 2024.

## Provenance

The baseline code and manual crosswalk were supplied in Nidhi Patel’s project ZIP. MD Sahib and Nidhi Patel are the project partners. Individual implementation credit and human annotation accuracy require the partners’ own records.
