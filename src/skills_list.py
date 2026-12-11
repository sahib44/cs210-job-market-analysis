"""Curated skills list + fast n-gram matcher (no regex per skill, so 124k postings is quick).
Edit SKILLS / ALIASES freely; re-run 01_build_db.py afterwards."""
import re

SKILLS = r"""
python sql java javascript typescript c++ c# golang scala ruby php swift kotlin matlab sas stata rstudio r\ programming
html css react angular vue node.js django flask spring git docker kubernetes terraform jenkins linux bash
aws azure gcp snowflake spark hadoop kafka airflow tableau power\ bi looker excel pandas numpy scikit-learn
tensorflow pytorch machine\ learning deep\ learning nlp statistics a/b\ testing data\ visualization etl
data\ modeling data\ warehouse mongodb postgresql mysql oracle salesforce sap quickbooks netsuite
crm seo google\ analytics social\ media content\ creation copywriting market\ research
project\ management agile scrum jira budgeting forecasting financial\ reporting financial\ modeling gaap
accounting auditing accounts\ payable accounts\ receivable payroll tax
patient\ care electronic\ health\ records medication\ administration cpr triage phlebotomy hipaa
autocad solidworks cad plc quality\ control lean six\ sigma supply\ chain logistics inventory
customer\ service sales negotiation cold\ calling lead\ generation account\ management
recruiting onboarding employee\ relations training
communication leadership teamwork problem\ solving time\ management microsoft\ office
cybersecurity networking firewall siem penetration\ testing
""".replace("\\ ", "_").split()
SKILLS = sorted({s.replace("_", " ") for s in SKILLS})

ALIASES = {
    "powerbi": "power bi", "ms excel": "excel", "microsoft excel": "excel", "js": "javascript",
    "k8s": "kubernetes", "ehr": "electronic health records", "r studio": "rstudio",
    "scikit learn": "scikit-learn", "sklearn": "scikit-learn", "nodejs": "node.js",
    "postgres": "postgresql", "golang": "golang", "ab testing": "a/b testing",
    "natural language processing": "nlp", "amazon web services": "aws",
    "google cloud": "gcp", "customer support": "customer service",
}
_LOOKUP = {s: s for s in SKILLS}
_LOOKUP.update(ALIASES)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9\+#\./]*")


def tokens(text):
    return [t.rstrip("./") or t for t in _TOKEN.findall(text.lower())]


def extract_skills(text):
    toks = tokens(text)
    found = set()
    for n in (1, 2, 3):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if g in _LOOKUP:
                found.add(_LOOKUP[g])
    return found
