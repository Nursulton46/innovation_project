
"""Export wave-energy patent abstracts from EPO PATSTAT for local NLP analysis."""

from datetime import date
from pathlib import Path
from sqlalchemy import and_, func, or_

from epo.tipdata.patstat import PatstatClient
from epo.tipdata.patstat.database.models import (
    TLS201_APPLN,               # applications
    TLS202_APPLN_TITLE,         # titles
    TLS203_APPLN_ABSTR,         # abstracts
    TLS224_APPLN_CPC,           # CPC classification
)


# ---------------------------------------------------------------- environment
ENV = "PROD"  # change to "PROD" for the full PATSTAT database
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "step1"
OUTPUT_CSV = OUTPUT_DIR / "wave_energy_patents.csv"
MIN_FILING_DATE = date(2005, 1, 1)
ABSTRACT_LANGUAGE = "en"

patstat = PatstatClient(env=ENV)
db = patstat.orm()

# ---------------------------------------------------------------- sector definition
SECTOR_NAME = "Wave energy"
SECTOR_CPC_PREFIXES = (      # select applications with at least one matching CPC prefix
    "Y02E10/30",             # energy from the sea
    "Y02E10/32",             # oscillating water column
    "Y02E10/38",             # wave energy or tidal swell
    "F03B13/14",             # F03B 13/14 – 13/24: machines using wave energy
    "F03B13/16",
    "F03B13/18",
    "F03B13/20",
    "F03B13/22",
    "F03B13/24",
)
SECTOR_KEYWORDS = (
    "wave energy converter",
    "oscillating water column",
    "wave power",
    "wave energy harvesting",
)

def keyword_condition(terms):
    """OR-condition: any term appears in the title or in the abstract (case-insensitive)."""
    if not terms:
        raise ValueError("SECTOR_KEYWORDS must not be empty")
    title = func.lower(TLS202_APPLN_TITLE.appln_title)
    abstract = func.lower(TLS203_APPLN_ABSTR.appln_abstract)
    return or_(
        *(title.like(f"%{t.lower()}%") for t in terms),
        *(abstract.like(f"%{t.lower()}%") for t in terms),
    )


def symbol_prefix_condition(symbol_column, codes):
    """OR-condition: the blank-stripped classification symbol starts with one of the codes."""
    if not codes:
        raise ValueError("SECTOR_CPC_PREFIXES must not be empty")
    symbol = func.replace(symbol_column, " ", "")
    return or_(*(symbol.like(code.replace(" ", "") + "%") for code in codes))


# Base columns shown for every application
APPLN_COLUMNS = (
    TLS201_APPLN.appln_id,
    TLS201_APPLN.appln_auth,
    TLS201_APPLN.appln_nr,
    TLS201_APPLN.appln_kind,
    TLS201_APPLN.appln_filing_date,
)

def query_by_keywords(*columns):
    """Applications whose title or abstract contains a wave-energy keyword."""
    return (
        db.query(*columns)
        .select_from(TLS201_APPLN)
        .outerjoin(TLS202_APPLN_TITLE, TLS201_APPLN.appln_id == TLS202_APPLN_TITLE.appln_id)
        .outerjoin(TLS203_APPLN_ABSTR, TLS201_APPLN.appln_id == TLS203_APPLN_ABSTR.appln_id)
        .filter(keyword_condition(SECTOR_KEYWORDS),
                TLS201_APPLN.appln_filing_date >= MIN_FILING_DATE)
    )


def query_by_cpc(*columns):
    """Applications with at least one wave-energy CPC prefix."""
    return (
        db.query(*columns)
        .select_from(TLS201_APPLN)
        .join(TLS224_APPLN_CPC, TLS201_APPLN.appln_id == TLS224_APPLN_CPC.appln_id)
        .filter(symbol_prefix_condition(TLS224_APPLN_CPC.cpc_class_symbol, SECTOR_CPC_PREFIXES),
                TLS201_APPLN.appln_filing_date >= MIN_FILING_DATE)
    )

appln_id = TLS201_APPLN.appln_id.label("appln_id")

# Retrieve unique application IDs using either strategy. Only IDs are needed
# for the UNION; title and abstract text is fetched once in the final query.
q_keywords = query_by_keywords(appln_id).distinct()
q_cpc = query_by_cpc(appln_id).distinct()

wave_ids = (
    q_keywords
    .union(q_cpc)
    .subquery()
)

# This is the dataset to export: one row per application with an English
# abstract. CPC-only and keyword-only matches are both retained.
q_wave = (
    db.query(*APPLN_COLUMNS,
             TLS202_APPLN_TITLE.appln_title,
             TLS203_APPLN_ABSTR.appln_abstract)
    .select_from(TLS201_APPLN)
    .join(wave_ids, TLS201_APPLN.appln_id == wave_ids.c.appln_id)
    .join(TLS203_APPLN_ABSTR,
          TLS201_APPLN.appln_id == TLS203_APPLN_ABSTR.appln_id)
    .outerjoin(TLS202_APPLN_TITLE,
               and_(TLS201_APPLN.appln_id == TLS202_APPLN_TITLE.appln_id,
                    TLS202_APPLN_TITLE.appln_title_lg == "en"))
    .filter(TLS201_APPLN.appln_filing_date >= MIN_FILING_DATE,
            TLS203_APPLN_ABSTR.appln_abstract_lg == ABSTRACT_LANGUAGE,
            TLS203_APPLN_ABSTR.appln_abstract.isnot(None))
    .distinct()
    .order_by(TLS201_APPLN.appln_filing_date, TLS201_APPLN.appln_id)
)

df_wave = patstat.df(q_wave)
df_wave = df_wave.dropna(subset=["appln_abstract"])
df_wave = df_wave[df_wave["appln_abstract"].astype(str).str.strip().ne("")]
df_wave = df_wave.drop_duplicates(subset=["appln_id"]).reset_index(drop=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df_wave.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print(f"Sector: {SECTOR_NAME} | PATSTAT environment: {ENV}")
print(f"Exported {len(df_wave):,} applications with English abstracts")
print(f"CSV saved to: {OUTPUT_CSV.resolve()}")
print("Download wave_energy_patents.csv and place it next to pr2_plot.py on your PC.")
