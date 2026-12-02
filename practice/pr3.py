
from pathlib import Path
import pandas as pd

# ============================================================
# STEP 3 — EXTRACT PATENTS OF INVENTION
# ============================================================

# Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "outputs" / "step1"
OUTPUT_DIR = BASE_DIR / "outputs" / "patents"

INPUT_FILE = INPUT_DIR / "TLS201.csv"
OUTPUT_FILE = OUTPUT_DIR / "TLS201.csv"

# ------------------------------------------------------------
# 1. Read original TLS201
# ------------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

# Read as strings to preserve patent numbers and identifiers
df = pd.read_csv(
    INPUT_FILE,
    dtype=str,
    keep_default_na=False
)

print("=== ORIGINAL WAVE-ENERGY DATASET ===")
print("Total applications:", len(df))

# ------------------------------------------------------------
# 2. Validate the required column
# ------------------------------------------------------------

if "ipr_type" not in df.columns:
    raise ValueError(
        "Column 'ipr_type' is missing from TLS201.csv.\n"
        "Re-export TLS201 from PATSTAT including ipr_type.\n"
        f"Available columns: {list(df.columns)}"
    )

# ------------------------------------------------------------
# 3. Inspect intellectual property types
# ------------------------------------------------------------

types = df["ipr_type"].str.strip().str.upper()

print("\nIPR type distribution:")
print(
    types.replace("", "(missing)")
    .value_counts(dropna=False)
    .to_string()
)

# ------------------------------------------------------------
# 4. Keep patents of invention only
# ------------------------------------------------------------

patents = df.loc[types == "PI"].copy()

print("\n=== PATENT-ONLY DATASET ===")
print("Patent applications:", len(patents))
print("Excluded applications:", len(df) - len(patents))

if "appln_id" in patents.columns:
    print(
        "Unique application IDs:",
        patents["appln_id"].nunique()
    )

if "docdb_family_id" in patents.columns:
    print(
        "Unique DOCDB families:",
        patents["docdb_family_id"]
        .replace("", pd.NA)
        .dropna()
        .nunique()
    )

# ------------------------------------------------------------
# 5. Save new TLS201
# ------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

patents.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

print("\nSaved to:", OUTPUT_FILE)
print("Columns preserved:", len(patents.columns))
print("Original TLS201.csv remains unchanged.")
