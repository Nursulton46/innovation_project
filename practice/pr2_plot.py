"""Rank and plot patents from the CSV exported by pr1(2).py on PATSTAT."""

from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import umap
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import pandas as pd

# Download this CSV from PATSTAT and put it next to this script. Running the
# scripts together in one folder also works without moving the exported CSV.
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "wave_energy_patents.csv"
if not DATA_FILE.is_file():
    DATA_FILE = SCRIPT_DIR / "outputs" / "step1" / "wave_energy_patents.csv"
OUTPUT_DIR = SCRIPT_DIR / "outputs" / "plots"

if not DATA_FILE.is_file():
    raise FileNotFoundError(
        "Missing wave_energy_patents.csv. Download it from PATSTAT and place "
        "it next to pr2_plot.py (or in outputs/step1/)."
    )

candidates = pd.read_csv(DATA_FILE, encoding="utf-8-sig", low_memory=False)
required_columns = {"appln_id", "appln_title", "appln_filing_date", "appln_abstract"}
missing_columns = required_columns - set(candidates.columns)
if missing_columns:
    raise ValueError(f"Missing columns in {DATA_FILE}: {sorted(missing_columns)}")

candidates = candidates.dropna(subset=["appln_abstract"])
candidates = candidates[candidates["appln_abstract"].astype(str).str.strip().ne("")]
candidates = candidates.drop_duplicates(subset=["appln_id"]).reset_index(drop=True)
if len(candidates) < 5:
    raise ValueError(f"UMAP requires at least 5 candidates; found {len(candidates)}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Loaded {len(candidates):,} patents from {DATA_FILE}")

SBERT_MODEL = "graziasveva93/sbert-adapt-ub"
TOP_N_DISPLAY = 5                   # rows shown in the ranking tables
TOP_K = 100                         # size of the top lists compared in the overlap and the maps
RANDOM_STATE = 42                   # for a reproducible UMAP projection

SECTOR_DESCRIPTION = """
Wave energy is a renewable energy sector focused on technologies that capture and convert the mechanical and kinetic energy of ocean and sea surface waves into usable energy, primarily 
electricity. The sector includes the design, development, and operation of wave energy converters (WECs), such as point absorbers, oscillating water columns (OWCs), oscillating wave surge 
converters, attenuators, overtopping devices, and submerged pressure-differential systems. Relevant technologies involve floating and submerged structures, buoys, hydraulic and mechanical 
power take-off (PTO) systems, linear generators, turbines, mooring systems, and energy conversion mechanisms. The sector also encompasses wave resource assessment, hydrodynamic modeling, wave 
forecasting, energy capture optimization, device control, power generation efficiency, offshore deployment, and integration with electrical grids. Its primary objective is to harness ocean 
wave motion for sustainable energy production.
"""



def rank_by(df, score_col):
    """Return a copy of df sorted by score_col (descending) with a 1-based rank column."""
    ranked = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked


def top_table(ranked, score_col, n=TOP_N_DISPLAY):
    """The n best-ranked applications, with the columns needed to judge them."""
    cols = ["rank", "appln_id", "appln_title", "appln_filing_date", score_col, "appln_abstract"]
    return ranked[cols].head(n)


def top_k_ids(ranked, k=TOP_K):
    """The set of appln_ids among the k best-ranked applications."""
    return set(ranked["appln_id"].head(k))



TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9]+\b")


def tokenize(text):
    """Lower-case alphanumeric tokens."""
    return TOKEN_PATTERN.findall(text.lower())


bm25 = BM25Okapi([tokenize(text) for text in candidates["appln_abstract"].astype(str)])
candidates["bm25_score"] = bm25.get_scores(tokenize(SECTOR_DESCRIPTION))

ranked_bm25 = rank_by(candidates, "bm25_score")
top_table(ranked_bm25, "bm25_score").to_csv(OUTPUT_DIR / "top_bm25.csv", index=False)



model = SentenceTransformer(SBERT_MODEL)

abstract_embeddings = model.encode(
    candidates["appln_abstract"].astype(str).tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)
sector_embedding = model.encode(SECTOR_DESCRIPTION, convert_to_numpy=True, normalize_embeddings=True)

print("Embedding matrix:", abstract_embeddings.shape)   # (n_patents, embedding_dim)


candidates["sbert_similarity"] = abstract_embeddings @ sector_embedding   # cosine similarity

ranked_sbert = rank_by(candidates, "sbert_similarity")
top_table(ranked_sbert, "sbert_similarity").to_csv(OUTPUT_DIR / "top_sbert.csv", index=False)


n = min(TOP_N_DISPLAY, len(candidates))
comparison_top = pd.DataFrame(
    {
        "rank": range(1, n + 1),
        "BM25 appln_id": ranked_bm25["appln_id"].head(n).values,
        "BM25 title": ranked_bm25["appln_title"].head(n).values,
        "SBERT appln_id": ranked_sbert["appln_id"].head(n).values,
        "SBERT title": ranked_sbert["appln_title"].head(n).values,
    }
)
print("\nTop-ranked patents:\n", comparison_top.to_string(index=False))
comparison_top.to_csv(OUTPUT_DIR / "top_patent_comparison.csv", index=False)


k = min(TOP_K, len(candidates))   # cannot take more patents than there are candidates

bm25_top_ids = top_k_ids(ranked_bm25, k)
sbert_top_ids = top_k_ids(ranked_sbert, k)
overlap = bm25_top_ids & sbert_top_ids

print(f"Candidates: {len(candidates)} | top-K: {k}")
print(f"Patents appearing in both top-{k} lists: {len(overlap)}")
print(f"Top-{k} overlap: {len(overlap) / k:.1%}")

candidates["in_bm25_top"] = candidates["appln_id"].isin(bm25_top_ids)
candidates["in_sbert_top"] = candidates["appln_id"].isin(sbert_top_ids)


umap_input = np.vstack([abstract_embeddings, sector_embedding.reshape(1, -1)])

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=min(15, len(umap_input) - 1),
    min_dist=0.1,
    metric="cosine",
    random_state=RANDOM_STATE,
)
coords = reducer.fit_transform(umap_input)

candidates[["UMAP_1", "UMAP_2"]] = coords[:-1]   # one point per patent
sector_xy = coords[-1]                            # the technology description
candidates.to_csv(OUTPUT_DIR / "wave_energy_scored.csv", index=False, encoding="utf-8-sig")



def plot_retrieval_map(df, highlight_col, highlight_label, title, query_xy, filename):
    """UMAP map of all candidates, highlighting the patents selected by one method."""
    selected = df[df[highlight_col]]
    background = df[~df[highlight_col]]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(background["UMAP_1"], background["UMAP_2"], s=10, alpha=0.15,
               label="Other candidate patents")
    ax.scatter(selected["UMAP_1"], selected["UMAP_2"], s=45, alpha=0.8,
               label=highlight_label)
    ax.scatter(*query_xy, marker="*", s=350, label="Wave-energy sector description")

    ax.set_xlabel("UMAP dimension 1")
    ax.set_ylabel("UMAP dimension 2")
    ax.set_title(title)
    ax.legend()
    fig.savefig(OUTPUT_DIR / filename, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


plot_retrieval_map(
    candidates,
    highlight_col="in_bm25_top",
    highlight_label=f"BM25 top {k}",
    title="BM25 retrieval of wave-energy patents",
    query_xy=sector_xy,
    filename="wave_energy_bm25.png",
)


plot_retrieval_map(
    candidates,
    highlight_col="in_sbert_top",
    highlight_label=f"Sentence-BERT top {k}",
    title="Semantic retrieval of wave-energy patents",
    query_xy=sector_xy,
    filename="wave_energy_sbert.png",
)

print(f"Plots and ranking CSV files saved to: {OUTPUT_DIR}")
