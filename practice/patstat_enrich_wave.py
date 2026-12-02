"""Export PATSTAT metadata for the wave-energy applications already retrieved.

Run on the EPO Technology Intelligence Platform (TIP) in ~/patent-work.
Input:  outputs/step1/wave_energy_patents.csv (must have appln_id).
Output: outputs/enrichment_<timestamp>/TLS201.csv, TLS206.csv, etc.

Each table is saved separately, preserving its relational keys. TLS212 covers
both citations MADE BY the selected patents and citations TO those patents.
An additional TLS211_publications.csv maps publications back to applications.
"""

from datetime import datetime
from itertools import islice
from pathlib import Path

import pandas as pd

from epo.tipdata.patstat import PatstatClient
from epo.tipdata.patstat.database.models import (
    TLS201_APPLN,
    TLS206_PERSON,
    TLS207_PERS_APPLN,
    TLS209_APPLN_IPC,
    TLS211_PAT_PUBLN,
    TLS212_CITATION,
    TLS214_NPL_PUBLN,
    TLS215_CITN_CATEG,
    TLS230_APPLN_TECHN_FIELD,
    TLS901_TECHN_FIELD_IPC,
)


# ------------------------------- Configuration ------------------------------
ENV = "PROD"
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "outputs" / "step1" / "wave_energy_patents.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / f"enrichment_{datetime.now():%Y%m%d_%H%M%S_%f}"
BATCH_SIZE = 400  # Keep IN() lists short; safe for databases with 1,000-item limits.
MAX_PATENTS = None  # Set to 50 for a quick server-side test, then use None.

# Exact user-requested attributes, with identifiers needed for future joins.
TABLE_FIELDS = {
    "TLS201": ("appln_id", "appln_nr", "appln_nr_epodoc", "docdb_family_size",
               "ipr_type", "nb_inventors", "nb_applicants", "earliest_publn_year"),
    "TLS206": ("person_id", "person_name", "person_address", "person_ctry_code",
               "nuts", "nuts_level", "doc_std_name", "psn_id"),
    "TLS207": ("appln_id", "applt_seq_nr", "invt_seq_nr", "person_id"),
    "TLS209": ("appln_id", "ipc_class_symbol"),
    "TLS212": ("cited_npl_publn_id", "cited_pat_publn_id", "cited_appln_id", "citn_id",
               "pat_publn_id", "citn_replenished"),
    "TLS214": ("npl_biblio", "npl_doi", "npl_publn_date", "npl_publn_id", "npl_type"),
    "TLS215": ("citn_categ", "citn_id", "citn_replenished", "pat_publn_id"),
    "TLS230": ("appln_id", "techn_field_nr", "weight"),
    "TLS901": ("techn_field", "techn_field_nr", "techn_sector"),
    "TLS211_publications": ("appln_id", "pat_publn_id"),
}

# The citation primary key has THREE fields: citn_id alone is not unique.
CITATION_KEY = ("pat_publn_id", "citn_replenished", "citn_id")


def batches(items, size=BATCH_SIZE):
    """Yield bounded batches without generating a huge SQL IN expression."""
    stream = iter(items)
    while True:
        batch = list(islice(stream, size))
        if not batch:
            return
        yield batch


def cols(model, fields):
    """Explicitly label every selected ORM column for stable CSV headers."""
    return [getattr(model, field).label(field) for field in fields]


def check_schema():
    """Give a clear message if the installed TIP models have changed."""
    models = {
        "TLS201": TLS201_APPLN,
        "TLS206": TLS206_PERSON,
        "TLS207": TLS207_PERS_APPLN,
        "TLS209": TLS209_APPLN_IPC,
        "TLS212": TLS212_CITATION,
        "TLS214": TLS214_NPL_PUBLN,
        "TLS215": TLS215_CITN_CATEG,
        "TLS230": TLS230_APPLN_TECHN_FIELD,
        "TLS901": TLS901_TECHN_FIELD_IPC,
        "TLS211_publications": TLS211_PAT_PUBLN,
    }
    for name, model in models.items():
        for field in TABLE_FIELDS[name]:
            if not hasattr(model, field):
                raise RuntimeError(f"Missing PATSTAT model field: {name}.{field}")


class CSVOutput:
    """Write one table incrementally to avoid holding large tables in RAM."""

    def __init__(self, name, columns):
        self.name = name
        self.columns = list(columns)
        self.path = OUTPUT_DIR / f"{name}.csv"
        pd.DataFrame(columns=self.columns).to_csv(self.path, index=False,
                                                  encoding="utf-8-sig")
        self.total = 0

    def append(self, df):
        if df.empty:
            return
        missing = set(self.columns) - set(df.columns)
        if missing:
            raise ValueError(f"{self.name}: missing returned columns {sorted(missing)}")
        block = df[self.columns].drop_duplicates()
        block.to_csv(self.path, index=False, header=False, mode="a",
                     encoding="utf-8")
        self.total += len(block)


def select_by_ids(db, patstat, model, fields, key_column, id_batch):
    """Run one bound ORM query and materialize only this batch."""
    query = (db.query(*cols(model, fields))
             .select_from(model)
             .filter(key_column.in_(id_batch)))
    return patstat.df(query)


def simple_table(db, patstat, name, model, key_column, all_ids):
    output = CSVOutput(name, TABLE_FIELDS[name])
    for index, chunk in enumerate(batches(all_ids), 1):
        frame = select_by_ids(db, patstat, model, TABLE_FIELDS[name],
                              key_column, chunk)
        output.append(frame)
        if index % 25 == 0:
            print(f"  {name}: processed {index * BATCH_SIZE:,} IDs", flush=True)
    print(f"  {name}: {output.total:,} rows", flush=True)
    return output


def export_people(db, patstat, app_ids):
    """TLS206 has no appln_id; link via TLS207 and deduplicate person IDs."""
    output = CSVOutput("TLS206", TABLE_FIELDS["TLS206"])
    seen_people = set()
    for chunk in batches(app_ids):
        query = (db.query(*cols(TLS206_PERSON, TABLE_FIELDS["TLS206"]))
                 .select_from(TLS206_PERSON)
                 .join(TLS207_PERS_APPLN,
                       TLS206_PERSON.person_id == TLS207_PERS_APPLN.person_id)
                 .filter(TLS207_PERS_APPLN.appln_id.in_(chunk)))
        frame = patstat.df(query)
        if frame.empty:
            continue
        frame = frame.drop_duplicates(subset=["person_id"])
        frame = frame[~frame["person_id"].isin(seen_people)]
        seen_people.update(int(x) for x in frame["person_id"].dropna())
        output.append(frame)
    print(f"  TLS206: {output.total:,} unique persons", flush=True)
    return output


def export_publications(db, patstat, app_ids):
    """Keep the TLS211 mapping: citations refer to publications, not applications."""
    output = CSVOutput("TLS211_publications", TABLE_FIELDS["TLS211_publications"])
    pub_ids = set()
    for chunk in batches(app_ids):
        frame = select_by_ids(db, patstat, TLS211_PAT_PUBLN,
                              TABLE_FIELDS["TLS211_publications"],
                              TLS211_PAT_PUBLN.appln_id, chunk)
        output.append(frame)
        if not frame.empty:
            pub_ids.update(int(x) for x in frame["pat_publn_id"].dropna() if int(x) > 0)
    print(f"  TLS211 publications: {len(pub_ids):,} IDs", flush=True)
    return sorted(pub_ids)


def export_citations(db, patstat, app_ids, pub_ids):
    """TLS212: include outgoing and incoming citations, once per citation key.

    Incoming includes both cited publication ID and directly cited application
    ID (which the EPO catalog says can represent independent references).
    """
    citation_records = {}  # citation primary key -> record + direction

    filters = (
        ("outgoing", TLS212_CITATION.pat_publn_id, pub_ids),
        ("incoming", TLS212_CITATION.cited_pat_publn_id, pub_ids),
        ("incoming", TLS212_CITATION.cited_appln_id, app_ids),
    )
    for direction, column, ids in filters:
        for batch_no, chunk in enumerate(batches(ids), 1):
            frame = select_by_ids(db, patstat, TLS212_CITATION,
                                  TABLE_FIELDS["TLS212"], column, chunk)
            for record in frame.to_dict("records"):
                key = tuple(int(record[name]) for name in CITATION_KEY)
                previous = citation_records.get(key)
                if previous is None:
                    record["citation_direction"] = direction
                    citation_records[key] = record
                elif previous["citation_direction"] != direction:
                    previous["citation_direction"] = "both"
            if batch_no % 25 == 0:
                print(f"  TLS212 {direction}: {batch_no * BATCH_SIZE:,} IDs, "
                      f"{len(citation_records):,} unique citations", flush=True)
        print(f"  TLS212: completed {direction} scan on {column.key}", flush=True)

    output = CSVOutput("TLS212", (*TABLE_FIELDS["TLS212"], "citation_direction"))
    # Send records to CSV in bounded blocks; the dictionary already deduplicated
    # the citation primary keys encountered across the three query strategies.
    iterator = iter(citation_records.values())
    while True:
        block = list(islice(iterator, 5000))
        if not block:
            break
        output.append(pd.DataFrame.from_records(block))

    npl_ids = sorted({int(r["cited_npl_publn_id"])
                      for r in citation_records.values()
                      if pd.notna(r["cited_npl_publn_id"]) and int(r["cited_npl_publn_id"]) > 0})
    citing_pub_ids = sorted({key[0] for key in citation_records})
    citation_keys = set(citation_records)
    print(f"  TLS212: {output.total:,} unique citations", flush=True)
    return npl_ids, citing_pub_ids, citation_keys


def export_citation_categories(db, patstat, citing_pub_ids, citation_keys):
    """TLS215 shares the full (publication, replenished, citation) PK."""
    output = CSVOutput("TLS215", TABLE_FIELDS["TLS215"])
    for chunk in batches(citing_pub_ids):
        frame = select_by_ids(db, patstat, TLS215_CITN_CATEG,
                              TABLE_FIELDS["TLS215"],
                              TLS215_CITN_CATEG.pat_publn_id, chunk)
        if frame.empty:
            continue
        keys = zip(frame["pat_publn_id"], frame["citn_replenished"], frame["citn_id"])
        keep = [tuple(int(x) for x in key) in citation_keys for key in keys]
        output.append(frame.loc[keep])
    print(f"  TLS215: {output.total:,} categories", flush=True)
    return output


def export_techn_field_lookup(db, patstat, techn_field_ids):
    """TLS901 is an IPC-to-field map; export unique field labels only."""
    output = CSVOutput("TLS901", TABLE_FIELDS["TLS901"])
    if techn_field_ids:
        query = (db.query(*cols(TLS901_TECHN_FIELD_IPC, TABLE_FIELDS["TLS901"]))
                 .select_from(TLS901_TECHN_FIELD_IPC)
                 .filter(TLS901_TECHN_FIELD_IPC.techn_field_nr.in_(sorted(techn_field_ids)))
                 .distinct())
        output.append(patstat.df(query))
    print(f"  TLS901: {output.total:,} distinct technology field labels", flush=True)
    return output


def main():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Patent ID CSV not found: {INPUT_CSV}")
    check_schema()
    try:
        ids = pd.read_csv(INPUT_CSV, usecols=["appln_id"])["appln_id"]
    except ValueError as exc:
        raise ValueError("Input CSV must contain the appln_id column") from exc
    app_ids = sorted({int(x) for x in ids.dropna() if int(x) > 0})
    if not app_ids:
        raise ValueError("No valid application IDs found in the input CSV")
    if MAX_PATENTS is not None:
        app_ids = app_ids[:MAX_PATENTS]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    print(f"PATSTAT {ENV} | {len(app_ids):,} applications | Batch size {BATCH_SIZE}")
    print(f"Input:  {INPUT_CSV}")
    print(f"Output: {OUTPUT_DIR}", flush=True)

    patstat = PatstatClient(env=ENV)
    db = patstat.orm()
    exported = []
    try:
        for name, model, key in (
            ("TLS201", TLS201_APPLN, TLS201_APPLN.appln_id),
            ("TLS207", TLS207_PERS_APPLN, TLS207_PERS_APPLN.appln_id),
            ("TLS209", TLS209_APPLN_IPC, TLS209_APPLN_IPC.appln_id),
        ):
            exported.append(simple_table(db, patstat, name, model, key, app_ids))

        exported.append(export_people(db, patstat, app_ids))

        # Export TLS230 and retain field IDs for the TLS901 labels.
        fields_output = CSVOutput("TLS230", TABLE_FIELDS["TLS230"])
        techn_field_ids = set()
        for chunk in batches(app_ids):
            frame = select_by_ids(db, patstat, TLS230_APPLN_TECHN_FIELD,
                                  TABLE_FIELDS["TLS230"],
                                  TLS230_APPLN_TECHN_FIELD.appln_id, chunk)
            fields_output.append(frame)
            if not frame.empty:
                techn_field_ids.update(int(x) for x in frame["techn_field_nr"].dropna())
        exported.append(fields_output)
        print(f"  TLS230: {fields_output.total:,} rows", flush=True)
        exported.append(export_techn_field_lookup(db, patstat, techn_field_ids))

        pub_ids = export_publications(db, patstat, app_ids)
        npl_ids, citing_pub_ids, citation_keys = export_citations(
            db, patstat, app_ids, pub_ids
        )
        exported.append(simple_table(db, patstat, "TLS214", TLS214_NPL_PUBLN,
                                     TLS214_NPL_PUBLN.npl_publn_id, npl_ids))
        exported.append(export_citation_categories(db, patstat,
                                                    citing_pub_ids, citation_keys))

        # A small audit file helps verify how much data came from each table.
        summary = pd.DataFrame(
            [(item.name, item.total, item.path.name) for item in exported],
            columns=["table", "rows", "filename"],
        )
        # TLS211/TLS212 outputs have already been written; report their counts.
        for name in ("TLS211_publications", "TLS212"):
            path = OUTPUT_DIR / f"{name}.csv"
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                import csv
                row_count = sum(1 for _ in csv.reader(handle)) - 1
            summary.loc[len(summary)] = (name, row_count, path.name)
        summary.to_csv(OUTPUT_DIR / "export_summary.csv", index=False)
        print("\nCompleted. Separate table CSVs saved in:", OUTPUT_DIR, flush=True)
        print(summary.to_string(index=False), flush=True)
    finally:
        patstat.close_session()  # Close before interpreter shutdown.


if __name__ == "__main__":
    main()
