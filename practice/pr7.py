"""Tutorial 2, notebook 21, adapted to the local wave-energy application export.

python pr7.py                     # TF-IDF, keywords, focal search, map
python pr7.py --full              # also GloVe, MiniLM, Patent SBERT, BERTopic
python pr7.py --full --ollama-model llama3.2  # also extract concepts locally
Core dependencies: pandas numpy scipy scikit-learn matplotlib threadpoolctl.
Full extras: gensim sentence-transformers bertopic umap-learn.
Optional input columns: technology (class), relevant (0/1 ground truth).
Use --focal ID ID ... for independently selected positive examples.
"""
import argparse
import json
import re
from datetime import datetime
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_curve
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
KEYWORDS = r"\b(?:wave[- ]energy|wave[- ]power|oscillating water column|point absorber)s?\b"
PATENT_MODEL = "graziasveva93/sbert-adapt-ub"


def read_corpus(args):
    paths = [BASE / "outputs/step1/wave_energy_patents.csv", BASE / "wave_energy_patents.csv"]
    path = args.input or next((p for p in paths if p.exists()), paths[0])
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    for col in ["appln_id", "appln_abstract"]:
        if col not in df:
            raise ValueError(f"{path} needs column {col}")
        df[col] = df[col].fillna("").str.strip()
        df = df[df[col].ne("")]
    if "appln_abstract_lg" in df:
        df = df[df.appln_abstract_lg.str.lower().isin(["en", "eng"])]
    df = df.drop_duplicates("appln_id").sort_values("appln_id")
    missing = set(args.focal) - set(df.appln_id)
    if missing:
        raise ValueError(f"Focal IDs missing from usable abstracts: {sorted(missing)}")
    fixed = df[df.appln_id.isin(args.focal)]
    if args.limit and len(df) > args.limit:
        if len(fixed) > args.limit:
            raise ValueError("Sample limit is smaller than the number of focal IDs.")
        others = df[~df.appln_id.isin(args.focal)]
        df = pd.concat([fixed, others.sample(args.limit-len(fixed), random_state=42)])
    df = df.sort_values("appln_id").reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("Need at least three applications with usable abstracts.")
    if "appln_title" not in df:
        df["appln_title"] = ""
    year = df.get("appln_filing_year", df.get("appln_filing_date", pd.Series(dtype=str)))
    df["year"] = pd.to_numeric(year.str[:4], errors="coerce").astype("Int64")
    df["year"] = df.year.where(df.year.between(1800, datetime.now().year))
    return path, df


def glove_vectors(texts):
    import gensim.downloader as api
    words = api.load("glove-wiki-gigaword-100")
    matrix = np.zeros((len(texts), words.vector_size), dtype="float32")
    for i, text in enumerate(texts):
        tokens = [t for t in re.findall(r"[a-z]+", text.lower()) if t in words]
        if tokens:
            matrix[i] = np.mean(words[tokens], axis=0)
    return normalize(matrix)


def concepts_for(df, args, folder):
    fields = ["function", "solution", "application"]
    if args.concepts:
        data = pd.read_json(args.concepts, lines=True, dtype={"appln_id": str})
        if not {"appln_id", *fields}.issubset(data.columns):
            raise ValueError("Concept JSONL needs appln_id, function, solution, application. "
                             "Tutorial row numbers refer to a different corpus.")
        data = data.set_index("appln_id", verify_integrity=True).reindex(df.appln_id)
        if data[fields].isna().any().any():
            raise ValueError("Need concept fields for every sampled application.")
        return data[fields].astype(str).agg(" ".join, axis=1).tolist()
    texts = []
    with (folder / "concepts.jsonl").open("w", encoding="utf-8") as output:
        for row in df.itertuples():
            prompt = ("Extract the technical function, solution and application from this "
                      "abstract. Return one JSON object with string fields function, solution, "
                      "application. Use unknown if absent. Abstract:\n" + row.appln_abstract)
            body = dict(model=args.ollama_model, prompt=prompt, format="json", stream=False,
                        options={"temperature": 0})
            req = Request("http://localhost:11434/api/generate", json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=240) as response:
                result = json.loads(json.load(response)["response"])
            if not all(isinstance(result.get(k), str) and result[k].strip() for k in fields):
                raise ValueError(f"Incomplete concept extraction for {row.appln_id}")
            output.write(json.dumps({"appln_id": row.appln_id, **result}) + "\n")
            output.flush()
            texts.append(" ".join(result[k] for k in fields))
    return texts


def neighbours(matrix):
    k = min(10, matrix.shape[0]-1)
    result = []
    for start in range(0, matrix.shape[0], 128):
        sim = cosine_similarity(matrix[start:start+128], matrix)
        sim[np.arange(len(sim)), start+np.arange(len(sim))] = -np.inf
        result.extend(np.argsort(-sim, axis=1, kind="stable")[:, :k])
    return np.asarray(result)


def project(matrix, df, name, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import TruncatedSVD
    if issparse(matrix):
        dims = min(50, min(matrix.shape)-1)
        matrix = (TruncatedSVD(dims, random_state=42).fit_transform(matrix)
                  if dims >= 1 and matrix.shape[1] > 1 else matrix.toarray())
    coords = TSNE(perplexity=min(30, (len(df)-1)/2), init="random",
                  learning_rate="auto", random_state=42).fit_transform(matrix)
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = df.get("technology", pd.Series("Application", index=df.index)).fillna("Unknown")
    for label in sorted(labels.unique()):
        xy = coords[labels.eq(label)]
        ax.scatter(*xy.T, s=10, alpha=.65, label=label)
    if labels.nunique() <= 15:
        ax.legend(fontsize=8)
    ax.set(title=f"{name} · application abstracts", xlabel="t-SNE 1", ylabel="t-SNE 2")
    fig.tight_layout()
    fig.savefig(out / f"map_{name}.png", dpi=150)
    plt.close(fig)


def evaluate(df, seeds, methods, out):
    eligible = ~df.index.isin(seeds)
    rows, curves = [], []
    for name, scores in methods.items():
        usable = np.flatnonzero(eligible)
        ranked = usable[np.argsort(-scores[usable], kind="stable")]
        if name == "keyword":
            ranked = ranked[scores[ranked] > 0]
        for rank, i in enumerate(ranked, 1):
            rows.append((name, rank, df.appln_id[i], df.appln_title[i], scores[i],
                         df.appln_abstract[i]))
        if "relevant" in df:
            truth = pd.to_numeric(df.relevant, errors="coerce")
            mask = eligible & truth.isin([0, 1])
            if truth[mask].nunique() == 2:
                p, r, thresholds = precision_recall_curve(truth[mask], scores[mask])
                curves.extend((name, t, a, b, int(mask.sum()))
                              for t, a, b in zip(thresholds, p, r))
    pd.DataFrame(rows, columns=["method", "rank", "appln_id", "title", "score",
                                "abstract"]).to_csv(out / "sector_search.csv", index=False)
    if curves:
        pd.DataFrame(curves, columns=["method", "threshold", "precision", "recall",
                                      "evaluated"]).to_csv(out / "precision_recall.csv", index=False)


def topics(df, vectors, out):
    from bertopic import BERTopic
    from umap import UMAP
    if len(df) < 15:
        raise ValueError("BERTopic needs a larger sample; use at least 15 rows.")
    model = BERTopic(umap_model=UMAP(n_neighbors=min(15,len(df)-1), n_components=5,
                                     metric="cosine", random_state=42),
                     min_topic_size=min(10, max(3, len(df)//10)))
    ids, _ = model.fit_transform(df.appln_abstract.tolist(), embeddings=vectors)
    model.get_topic_info().to_csv(out / "topics.csv", index=False)
    assigned = df[["appln_id", "appln_title", "year"]].assign(topic=ids)
    assigned.to_csv(out / "topic_assignments.csv", index=False)
    annual = assigned.groupby(["year","topic"]).size().rename("applications").reset_index()
    annual.to_csv(out / "topics_by_year.csv", index=False)
    counts = annual[annual.topic >= 0].pivot(index="year", columns="topic", values="applications")
    if not counts.empty:
        ax = counts.fillna(0)[counts.sum().nlargest(6).index].plot(marker="o")
        ax.set(xlabel="Filing year", ylabel="Sampled applications", title="Largest topics over time")
        ax.figure.tight_layout()
        ax.figure.savefig(out / "topics_by_year.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=BASE / "outputs/step3")
    parser.add_argument("--limit", type=int, default=1200, help="Sample size; 0 uses all rows")
    parser.add_argument("--focal", nargs="+", default=[], help="Known wave-energy application IDs")
    parser.add_argument("--full", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--concepts", type=Path, help="Concept JSONL keyed by appln_id")
    group.add_argument("--ollama-model", help="Installed local Ollama model for concept extraction")
    args = parser.parse_args()
    if args.limit < 0 or ((args.concepts or args.ollama_model) and not args.full):
        parser.error("Use a nonnegative limit and --full for concept encoding.")
    path, df = read_corpus(args)
    out = args.output / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"{len(df):,} applications from {path}\nResults: {out}", flush=True)
    docs = df.appln_abstract.tolist()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000,
                          sublinear_tf=True, dtype=np.float32)
    matrices = {"tfidf": vec.fit_transform(docs)}
    kw = df.appln_abstract.str.count(KEYWORDS, flags=re.I).to_numpy()
    if args.focal:
        seeds = np.flatnonzero(df.appln_id.isin(args.focal))
    else:
        # A reproducible starting point for inspection, not human relevance labels.
        hits = np.flatnonzero(kw > 0)
        seeds = hits[np.argsort(-kw[hits], kind="stable")][:min(5,len(df)-1)]
    if len(seeds) == len(df):
        raise ValueError("Leave at least one non-focal application to search.")
    df.assign(focal=df.index.isin(seeds), keyword_hits=kw).to_csv(out / "corpus.csv", index=False)
    methods = {"keyword": kw}
    near = {}
    agreement = []
    examples = []
    def analyse(name, matrix):
        idx = neighbours(matrix)
        near[name] = idx
        if "technology" in df:
            labels = df.technology.fillna("").to_numpy()
            k = min(5,idx.shape[1])
            reference = labels[:,None]
            known = (reference != "") & (labels[idx[:,:k]] != "")
            if known.any() and df.technology.nunique() > 1:
                agreement.append((name, np.mean((labels[idx[:,:k]] == reference)[known]), known.sum()))
        for i in (seeds if len(seeds) else [0]):
            for rank, j in enumerate(idx[i], 1):
                examples.append((name, df.appln_id[i], df.appln_title[i], rank, df.appln_id[j],
                                 df.appln_title[j], float(cosine_similarity(matrix[i:i+1],matrix[j:j+1])[0,0])))
        if len(seeds):
            methods[name] = cosine_similarity(matrix, matrix[seeds]).mean(axis=1)
        project(matrix, df, name, out)
        evaluate(df, seeds, methods, out)
        pd.DataFrame(examples, columns=["method","focal_id","focal_title","rank","neighbour_id",
                                        "neighbour_title","cosine"]).to_csv(out / "similar_patents.csv", index=False)
        if agreement:
            pd.DataFrame(agreement, columns=["method","same_class_share","labelled_pairs"]).to_csv(
                out / "neighbour_agreement.csv", index=False)
        overlaps = []
        for a,b in combinations(near, 2):
            fraction = [len(set(x)&set(y))/len(x) for x,y in zip(near[a],near[b])]
            overlaps.append((a,b,idx.shape[1],np.mean(fraction)))
        if overlaps:
            pd.DataFrame(overlaps, columns=["method_a","method_b","k","mean_overlap_share"]).to_csv(
                out / "method_overlap.csv", index=False)
        print(f"Finished {name}", flush=True)

    analyse("tfidf", matrices.pop("tfidf"))
    if args.full:
        analyse("glove", glove_vectors(docs))
        from sentence_transformers import SentenceTransformer
        for name, model_id in [("minilm","sentence-transformers/all-MiniLM-L6-v2"),
                               ("patent_sbert",PATENT_MODEL)]:
            model = SentenceTransformer(model_id)
            vectors = model.encode(docs, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
            analyse(name, vectors)
        if args.concepts or args.ollama_model:
            concepts = model.encode(concepts_for(df,args,out), normalize_embeddings=True)
            analyse("concepts", concepts)
            analyse("hybrid", normalize(vectors + concepts))
        topics(df, vectors, out)
    if not len(seeds):
        print("No keyword seed found. Supply --focal for focal-patent search.")
    print(f"Open {out / 'similar_patents.csv'}")

if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
