"""pr4.py — SBERT filtering of patent-only PATSTAT TLS201 applications.

Inputs:
    practice/outputs/patents/TLS201.csv         (created by pr3.py)
    practice/outputs/step1/wave_energy_patents.csv  (abstracts from PATSTAT)
Output:
    practice/outputs/patents/tls201_top.csv

Keep only patents of invention whose English abstract has cosine similarity
strictly greater than 0.60 to the same wave-energy sector description as pr2_plot.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# Paths work regardless of where you run the script from.
BASE_DIR = Path(__file__).resolve().parent
PATENTS_FILE = BASE_DIR / "outputs" / "patents" / "TLS201.csv"
ABSTRACTS_FILE = BASE_DIR / "outputs" / "step1" / "wave_energy_patents.csv"
OUTPUT_FILE = BASE_DIR / "outputs" / "patents" / "tls201_top.csv"

SBERT_MODEL = "graziasveva93/sbert-adapt-ub"  # Same model as pr2_plot.py
COSINE_THRESHOLD = 0.60  # Strictly greater than 0.60
BATCH_SIZE = 32

# Exactly the same sector description used in pr2_plot.py.
SECTOR_DESCRIPTION = """
Wave energy is a renewable energy sector focused on technologies that capture and convert the mechanical and kinetic energy of ocean and sea surface waves into usable energy, primarily 
electricity. The sector includes the design, development, and operation of wave energy converters (WECs), such as point absorbers, oscillating water columns (OWCs), oscillating wave surge 
converters, attenuators, overtopping devices, and submerged pressure-differential systems. Relevant technologies involve floating and submerged structures, buoys, hydraulic and mechanical 
power take-off (PTO) systems, linear generators, turbines, mooring systems, and energy conversion mechanisms. The sector also encompasses wave resource assessment, hydrodynamic modeling, wave 
forecasting, energy capture optimization, device control, power generation efficiency, offshore deployment, and integration with electrical grids. Its primary objective is to harness ocean 
wave motion for sustainable energy production.
"""


def main():
    for file in (PATENTS_FILE, ABSTRACTS_FILE):
        if not file.is_file():
            raise FileNotFoundError(f"Required file not found: {file}")

    # Read as strings to preserve application identifiers and leading zeros.
    patents = pd.read_csv(PATENTS_FILE, dtype=str, keep_default_na=False,
                          encoding="utf-8-sig", low_memory=False)
    if not {"appln_id", "ipr_type"}.issubset(patents.columns):
        raise ValueError("Patent-only TLS201.csv must contain appln_id and ipr_type.")

    patents["appln_id"] = patents["appln_id"].str.strip()
    patents = patents.loc[patents["ipr_type"].str.strip().str.upper() == "PI"].copy()
    patents = patents.loc[patents["appln_id"] != ""].copy()
    patents = patents.drop_duplicates(subset="appln_id")
    total_patents = len(patents)

    # TLS201 contains no abstract: retrieve it by matching appln_id.
    abstracts = pd.read_csv(ABSTRACTS_FILE, dtype=str, keep_default_na=False,
                            encoding="utf-8-sig", low_memory=False)
    required = {"appln_id", "appln_abstract"}
    if not required.issubset(abstracts.columns):
        raise ValueError(f"{ABSTRACTS_FILE} is missing: {sorted(required - set(abstracts.columns))}")

    abstracts["appln_id"] = abstracts["appln_id"].str.strip()
    abstracts["appln_abstract"] = abstracts["appln_abstract"].str.strip()
    abstracts = abstracts.loc[abstracts["appln_abstract"] != ""].copy()

    # When the export contains a language column, use English abstracts only.
    if "appln_abstract_lg" in abstracts.columns:
        abstracts = abstracts.loc[
            abstracts["appln_abstract_lg"].str.strip().str.lower() == "en"
        ].copy()

    # Multiple export rows for the same application can arise from joins.
    # Keep one nonempty abstract for each application.
    text_columns = ["appln_id", "appln_abstract"]
    if "appln_title" in abstracts.columns:
        text_columns.append("appln_title")
    abstracts = abstracts[text_columns].drop_duplicates(subset="appln_id")

    matched = patents.merge(abstracts, on="appln_id", how="inner", validate="one_to_one")
    scoreable_patents = len(matched)

    if scoreable_patents > 0:
        print(f"Scoring {scoreable_patents:,} patent abstracts using {SBERT_MODEL}...")
        model = SentenceTransformer(SBERT_MODEL)

        sector_embedding = model.encode(
            SECTOR_DESCRIPTION,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        abstract_embeddings = model.encode(
            matched["appln_abstract"].tolist(),
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        # Normalized dot product is cosine similarity.
        matched["sbert_similarity"] = abstract_embeddings @ sector_embedding
        top = matched.loc[matched["sbert_similarity"] > COSINE_THRESHOLD].copy()
        top = top.sort_values("sbert_similarity", ascending=False)
    else:
        print("No usable abstracts matched the patent-only TLS201 IDs.")
        matched["sbert_similarity"] = pd.Series(dtype=np.float32)
        top = matched.copy()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\n=== SBERT PATENT FILTER RESULTS ===")
    print(f"Total patents (PI) in TLS201:      {total_patents:,}")
    print(f"Patents with usable abstracts:     {scoreable_patents:,}")
    print(f"Patents without usable abstracts:  {total_patents - scoreable_patents:,}")
    print(f"Top similar patents (cosine > {COSINE_THRESHOLD:.2f}): {len(top):,}")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
