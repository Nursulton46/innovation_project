"""pr5.py — Local PATSTAT landscape of SBERT-selected wave-energy patent applications.

Input (from pr4):
    practice/outputs/patents/tls201_top.csv
Additional local exports:
    practice/outputs/step1/TLS206.csv, TLS207.csv, TLS230.csv, TLS901.csv
    practice/outputs/step1/TLS224.csv (optional: real CPC classifications)
    practice/outputs/step1/TLS209.csv (optional: IPC classifications)

Run: python practice/pr5.py
Output: practice/outputs/patents/analysis/  (CSV tables and PNG plots)

Scope: ONLY application IDs in tls201_top.csv (patents of invention, SBERT > 0.6).
Family-level calculations group those selected applications by docdb_family_id;
this is NOT necessarily complete worldwide family coverage.

No connection to TIP or use of epo.tipdata is required.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Allows plotting from Git Bash or a terminal without a display.
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


# ----------------------------- configuration -------------------------------
BASE_DIR = Path(__file__).resolve().parent
TOP_FILE = BASE_DIR / "outputs" / "patents" / "tls201_top.csv"
PATENT_TLS201_FILE = BASE_DIR / "outputs" / "patents" / "TLS201.csv"
EXPORT_DIR = BASE_DIR / "outputs" / "step1"
OUTPUT_DIR = BASE_DIR / "outputs" / "patents" / "analysis"

SECTOR_NAME = "Wave energy — selected patents (SBERT > 0.60)"
YEAR_MIN, YEAR_MAX = 2000, 2025
FAMILY_TIME_COLUMN = "earliest_filing_year"  # Earliest priority-related year
APPLN_TIME_COLUMN = "appln_filing_year"
TRUNCATED_YEARS = {"appln_filing_year": 3,
                   "earliest_filing_year": 3,
                   "earliest_publn_year": 1}
LAST_COMPLETE_YEAR = YEAR_MAX - max(TRUNCATED_YEARS[FAMILY_TIME_COLUMN],
                                     TRUNCATED_YEARS[APPLN_TIME_COLUMN])
IP5_OFFICES = ("EP", "US", "CN", "JP", "KR")
TOP_N = 8
SIMILARITY_THRESHOLD = 0.60
LEVELS = ("family", "application")


# ----------------------------- loading and joins ---------------------------
def load_csv(path, required=(), optional=False):
    if not path.is_file():
        if optional:
            print(f"[NOTICE] Optional file not found: {path.name}")
            return None
        raise FileNotFoundError(f"Required file missing: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False,
                     encoding="utf-8-sig", low_memory=False)
    df.columns = df.columns.str.strip()
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return df


def clean_id(df, *cols):
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    return df


def nonempty(df, *cols):
    keep = pd.Series(True, index=df.index)
    for col in cols:
        keep &= df[col].notna() & df[col].astype(str).str.strip().ne("")
    return df.loc[keep].copy()


def complete_application_metadata(top):
    """Enrich selected IDs from available exports; never invent priority/family IDs.

    pr4 can only preserve columns present in its original TLS201 input. The
    wave_energy_patents.csv export typically supplies authority/kind/filing date,
    while the TLS201 exports may supply priority-year and family identifiers.
    """
    top = clean_id(top.copy(), "appln_id")
    top = nonempty(top, "appln_id").drop_duplicates("appln_id")
    possible_sources = [
        PATENT_TLS201_FILE,
        EXPORT_DIR / "TLS201.csv",
        EXPORT_DIR / "wave_energy_patents.csv",
    ]
    metadata = (
        "ipr_type", "docdb_family_id", "appln_auth", "appln_kind",
        "appln_filing_date", "appln_filing_year", "earliest_filing_year",
        "earliest_publn_year", "granted", "docdb_family_size",
    )
    selected_ids = set(top["appln_id"])
    for path in possible_sources:
        source = load_csv(path, required={"appln_id"}, optional=True)
        if source is None:
            continue
        source = clean_id(source, "appln_id")
        source = source[source["appln_id"].isin(selected_ids)]
        available = [c for c in metadata if c in source.columns]
        if not available:
            continue
        # If an application appears repeatedly because of text/classification
        # joins, retain the first nonblank value for each attribute.
        source = source[["appln_id", *available]].copy()
        for c in available:
            source[c] = source[c].astype(str).str.strip()
            source[c] = source[c].replace({"": np.nan, "nan": np.nan, "None": np.nan})
        source = source.groupby("appln_id", as_index=False).first()
        for c in available:
            lookup = source.set_index("appln_id")[c]
            values = top["appln_id"].map(lookup)
            if c not in top.columns:
                top[c] = values.fillna("")
            else:
                empty = top[c].isna() | top[c].astype(str).str.strip().eq("")
                top.loc[empty, c] = values.loc[empty].fillna("")
        print(f"[INFO] Supplemented metadata from {path.relative_to(BASE_DIR)}")

    if "appln_filing_year" not in top.columns:
        top["appln_filing_year"] = ""
    if "appln_filing_date" in top.columns:
        derived = pd.to_datetime(top["appln_filing_date"], errors="coerce").dt.year
        missing_year = top["appln_filing_year"].astype(str).str.strip().eq("")
        top.loc[missing_year, "appln_filing_year"] = (
            derived.loc[missing_year].astype("Int64").astype(str).replace("<NA>", "")
        )

    required = ("appln_auth", "appln_filing_year")
    missing = [c for c in required if c not in top.columns or
               not top[c].astype(str).str.strip().ne("").any()]
    if missing:
        raise ValueError(
            "Cannot calculate even application-level results: missing "
            + ", ".join(missing)
            + ". Ensure outputs/step1/wave_energy_patents.csv contains "
              "appln_id, appln_auth, appln_filing_date; alternatively "
              "re-export those columns from TIP."
        )
    for optional_col in ("docdb_family_id", "appln_kind", "earliest_filing_year",
                         "earliest_publn_year", "granted", "docdb_family_size"):
        if optional_col not in top.columns:
            top[optional_col] = ""
    if "ipr_type" in top.columns:
        bad = top["ipr_type"].astype(str).str.strip().str.upper().ne("PI")
        print(f"[INFO] Filtering {int(bad.sum()):,} records that are not confirmed PI.")
        top = top.loc[~bad].copy()
    else:
        print("[WARNING] No ipr_type found: assuming pr4 selected PI records; cannot verify independently.")
    return top


def read_inputs():
    a = clean_id(load_csv(TOP_FILE, required={"appln_id"}), "appln_id")
    if "sbert_similarity" in a.columns:
        scores = pd.to_numeric(a["sbert_similarity"], errors="coerce")
        before = len(a)
        a = a.loc[scores > SIMILARITY_THRESHOLD].copy()
        if len(a) != before:
            print(f"[NOTICE] Removed {before - len(a):,} records scoring <= {SIMILARITY_THRESHOLD} or missing a score.")
    else:
        print("[WARNING] No sbert_similarity column; assuming pr4 has already filtered scores >0.60.")
    a = complete_application_metadata(a)
    if a.empty:
        raise ValueError("No qualifying applications in tls201_top.csv.")
    for year_col in ("appln_filing_year", "earliest_publn_year", "earliest_filing_year"):
        a[year_col] = pd.to_numeric(a[year_col], errors="coerce")
    if "granted" in a.columns:
        a["is_granted"] = a["granted"].str.strip().str.upper().map({"Y": 1, "N": 0})
    else:
        a["is_granted"] = np.nan
    if "docdb_family_size" in a.columns:
        a["family_size"] = pd.to_numeric(a["docdb_family_size"], errors="coerce")
    else:
        a["family_size"] = np.nan
    a["appln_auth"] = a["appln_auth"].astype(str).str.strip().str.upper()
    a["appln_kind"] = a["appln_kind"].astype(str).str.strip().str.upper()
    pct_known = a["appln_kind"].ne("")
    a["is_pct"] = ((a["appln_auth"] == "WO") &
                   a["appln_kind"].str.startswith("W")).astype(int)
    if not pct_known.all():
        print(f"[WARNING] {int((~pct_known).sum()):,} records lack appln_kind; PCT counts may be incomplete.")
    # Avoid grouping patents without a valid family ID into one fictitious family.
    a["docdb_family_id"] = a["docdb_family_id"].astype(str).str.strip()
    a.loc[a["docdb_family_id"].isin(["", "0", "nan", "None"]), "docdb_family_id"] = ""

    p = clean_id(load_csv(EXPORT_DIR / "TLS206.csv",
                          ["person_id", "person_ctry_code"]), "person_id")
    p["person_ctry_code"] = p["person_ctry_code"].str.strip().str.upper()
    p = nonempty(p, "person_id").drop_duplicates("person_id")
    r = clean_id(load_csv(EXPORT_DIR / "TLS207.csv",
                         ["appln_id", "person_id", "applt_seq_nr", "invt_seq_nr"]),
                 "appln_id", "person_id")
    r = nonempty(r, "appln_id", "person_id")
    for col in ("applt_seq_nr", "invt_seq_nr"):
        r[col] = pd.to_numeric(r[col], errors="coerce")
    r = r.drop_duplicates()
    t = clean_id(load_csv(EXPORT_DIR / "TLS230.csv",
                         ["appln_id", "techn_field_nr", "weight"]),
                 "appln_id", "techn_field_nr")
    t["weight"] = pd.to_numeric(t["weight"], errors="coerce")
    t = nonempty(t, "appln_id", "techn_field_nr")
    t = t[t["weight"].notna() & (t["weight"] > 0)].drop_duplicates()
    f = clean_id(load_csv(EXPORT_DIR / "TLS901.csv",
                         ["techn_field_nr", "techn_field", "techn_sector"]),
                 "techn_field_nr")
    f = f[["techn_field_nr", "techn_field", "techn_sector"]].drop_duplicates()
    if f.groupby("techn_field_nr", dropna=False).size().gt(1).any():
        print("[NOTICE] Conflicting TLS901 labels for a field number: keeping one mapping.")
    f = f.drop_duplicates("techn_field_nr")

    cpc = load_csv(EXPORT_DIR / "TLS224.csv",
                   ["appln_id", "cpc_class_symbol"], optional=True)
    if cpc is not None:
        cpc = clean_id(cpc, "appln_id").drop_duplicates()
    ipc = load_csv(EXPORT_DIR / "TLS209.csv",
                   ["appln_id", "ipc_class_symbol"], optional=True)
    if ipc is not None:
        ipc = clean_id(ipc, "appln_id").drop_duplicates()
    return a, p, r, t, f, cpc, ipc


# ----------------------------- scopes --------------------------------------
@dataclass(frozen=True)
class Scope:
    level: str
    units: pd.DataFrame  # columns: unit_id, year, is_pct, is_granted, family_size


def build_scopes(applications):
    """Build application units; add genuine family units only with real family/year IDs."""
    a = applications.copy()
    application_units = a.rename(columns={"appln_id": "unit_id",
                                          APPLN_TIME_COLUMN: "year"})[
        ["unit_id", "year", "is_pct", "is_granted", "family_size"]].copy()
    application_units = application_units[application_units["year"].between(YEAR_MIN, YEAR_MAX)]
    app_scope = Scope("application", application_units.reset_index(drop=True))

    fam = a[(a["docdb_family_id"] != "") & a[FAMILY_TIME_COLUMN].notna()].copy()
    missing_ids = int(a["docdb_family_id"].eq("").sum())
    missing_year = int((a["docdb_family_id"].ne("") & a[FAMILY_TIME_COLUMN].isna()).sum())
    if missing_ids:
        print(f"[WARNING] {missing_ids:,} applications lack docdb_family_id.")
    if missing_year:
        print(f"[WARNING] {missing_year:,} applications have a family ID but lack {FAMILY_TIME_COLUMN}.")
    if fam.empty:
        print("[WARNING] Family-level analysis SKIPPED: actual docdb_family_id and "
              "earliest_filing_year are unavailable. Re-export both from TLS201 on TIP. "
              "No fabricated family IDs or priority years will be used.")
        return [app_scope]

    family_units = (fam.groupby("docdb_family_id", as_index=False)
                    .agg(year=(FAMILY_TIME_COLUMN, "min"),
                         is_pct=("is_pct", "max"),
                         is_granted=("is_granted", "max"),
                         family_size=("family_size", "max"))
                    .rename(columns={"docdb_family_id": "unit_id"}))
    family_units = family_units[family_units["year"].between(YEAR_MIN, YEAR_MAX)]
    if family_units.empty:
        print("[WARNING] No families within the selected year range; application-level results only.")
        return [app_scope]
    return [Scope("family", family_units.reset_index(drop=True)), app_scope]


def _join_applications(scope, applications):
    """Join chosen units back to *selected top* TLS201 application rows only."""
    unit_key = "docdb_family_id" if scope.level == "family" else "appln_id"
    joined = scope.units[["unit_id", "year"]].merge(
        applications, left_on="unit_id", right_on=unit_key,
        how="inner", validate="one_to_many" if scope.level == "family" else "one_to_one"
    )
    return joined


def _tag(df, scope):
    return df.assign(scope=SECTOR_NAME, level=scope.level)


# ----------------------------- 7 requested functions -----------------------
def count_per_year(scope, only_pct=False):
    """Count selected family/application units by year; optionally only PCT-linked units."""
    df = scope.units
    if only_pct:
        df = df[df["is_pct"] == 1]
    out = df.groupby("year", as_index=False).size().rename(columns={"size": "n"})
    return _tag(out, scope)


def _split_equally(scope, unit_category, category):
    """Give each unit weight 1 split evenly over its distinct *known* categories."""
    pairs = unit_category[["unit_id", "year", category]].drop_duplicates().copy()
    pairs = pairs[pairs[category].notna() & pairs[category].astype(str).str.strip().ne("")]
    if pairs.empty:
        return _tag(pd.DataFrame(columns=[category, "year", "n_frac"]), scope)
    k = pairs.groupby("unit_id")["unit_id"].transform("size")
    pairs["fraction"] = 1.0 / k
    result = (pairs.groupby([category, "year"], as_index=False)["fraction"].sum()
              .rename(columns={"fraction": "n_frac"}))
    return _tag(result, scope)


def fractional_by_cpc_subclass(scope, applications, cpc):
    """CPC subclass (e.g. F03B): distinct subclasses counted fractionally per unit."""
    if cpc is None:
        raise FileNotFoundError("TLS224.csv needed for CPC analysis. TLS209.csv contains IPC, NOT CPC.")
    codes = cpc[["appln_id", "cpc_class_symbol"]].copy()
    codes["subclass"] = (codes["cpc_class_symbol"].astype(str)
                         .str.replace(r"\s+", "", regex=True).str.upper().str[:4])
    codes = codes[codes["subclass"].str.fullmatch(r"[A-HY][0-9]{2}[A-Z]", na=False)]
    joined = _join_applications(scope, applications)[["unit_id", "year", "appln_id"]]
    pairs = joined.merge(codes[["appln_id", "subclass"]].drop_duplicates(),
                         on="appln_id", how="inner")
    return _split_equally(scope, pairs, "subclass")


def fractional_by_ipc_subclass(scope, applications, ipc):
    """Optional correctly labeled IPC counterpart when TLS224 is unavailable."""
    codes = ipc[["appln_id", "ipc_class_symbol"]].copy()
    codes["subclass"] = (codes["ipc_class_symbol"].astype(str)
                         .str.replace(r"\s+", "", regex=True).str.upper().str[:4])
    codes = codes[codes["subclass"].str.fullmatch(r"[A-H][0-9]{2}[A-Z]", na=False)]
    joined = _join_applications(scope, applications)[["unit_id", "year", "appln_id"]]
    pairs = joined.merge(codes[["appln_id", "subclass"]].drop_duplicates(),
                         on="appln_id", how="inner")
    return _split_equally(scope, pairs, "subclass")


def fractional_by_country(scope, applications, people, links, role="applicant"):
    """Split each unit equally among its distinct applicants/inventors with known countries."""
    if role not in ("applicant", "inventor"):
        raise ValueError("role must be 'applicant' or 'inventor'")
    seq = "applt_seq_nr" if role == "applicant" else "invt_seq_nr"
    associations = links.loc[links[seq] > 0, ["appln_id", "person_id"]].drop_duplicates()
    selected = _join_applications(scope, applications)[["unit_id", "year", "appln_id"]]
    persons = (selected.merge(associations, on="appln_id", how="inner")
               .merge(people[["person_id", "person_ctry_code"]], on="person_id", how="inner"))
    persons = persons.rename(columns={"person_ctry_code": "ctry"})
    persons = persons[persons["ctry"].notna() & persons["ctry"].ne("")]
    persons = persons.drop_duplicates(["unit_id", "person_id", "ctry"])
    if persons.empty:
        return _tag(pd.DataFrame(columns=["ctry", "year", "n_frac", "role"]), scope)
    denominators = persons.groupby("unit_id")["person_id"].transform("nunique")
    persons["fraction"] = 1.0 / denominators
    out = (persons.groupby(["ctry", "year"], as_index=False)["fraction"].sum()
           .rename(columns={"fraction": "n_frac"}))
    return _tag(out, scope).assign(role=role)


def fractional_by_techn_field(scope, applications, tls230):
    """Weighted allocation by WIPO field; normalize to 1 for each selected unit."""
    selected = _join_applications(scope, applications)[["unit_id", "year", "appln_id"]]
    pairs = selected.merge(tls230[["appln_id", "techn_field_nr", "weight"]],
                           on="appln_id", how="inner")
    if pairs.empty:
        return _tag(pd.DataFrame(columns=["techn_field_nr", "year", "n_frac"]), scope)
    by_unit_field = (pairs.groupby(["unit_id", "year", "techn_field_nr"], as_index=False)
                     ["weight"].sum())
    totals = by_unit_field.groupby("unit_id")["weight"].transform("sum")
    by_unit_field = by_unit_field.loc[totals > 0].copy()
    by_unit_field["n_frac"] = by_unit_field["weight"] / totals.loc[totals > 0]
    out = by_unit_field.groupby(["techn_field_nr", "year"], as_index=False)["n_frac"].sum()
    return _tag(out, scope)


def count_by_office(scope, applications):
    """Distinct selected families/applications by office and unit year."""
    joined = _join_applications(scope, applications)[["unit_id", "year", "appln_auth"]]
    joined = joined.rename(columns={"appln_auth": "office"})
    joined = joined[joined["office"].notna() & joined["office"].ne("")]
    joined = joined.drop_duplicates(["unit_id", "year", "office"])
    out = joined.groupby(["office", "year"], as_index=False).size().rename(columns={"size": "n"})
    return _tag(out, scope)


def scope_profile(scope):
    """Profile complete years: units, PCT, first grant flag, family size."""
    units = scope.units[scope.units["year"] <= LAST_COMPLETE_YEAR]
    grant_known = units["is_granted"].notna()
    return pd.DataFrame([{
        "scope": SECTOR_NAME,
        "level": scope.level,
        "n": len(units),
        "n_pct": int(units["is_pct"].sum()),
        "n_granted": int(units.loc[grant_known, "is_granted"].sum()) if grant_known.any() else np.nan,
        "n_grant_status_known": int(grant_known.sum()),
        "mean_family_size": units["family_size"].mean(),
        "n_family_size_known": int(units["family_size"].notna().sum()),
        "complete_through_year": LAST_COMPLETE_YEAR,
    }])


# ----------------------------- CSV and plot helpers ------------------------
def save_csv(df, filename):
    target = OUTPUT_DIR / filename
    df.to_csv(target, index=False, encoding="utf-8-sig")
    print(f"  CSV: {filename} ({len(df):,} rows)")
    return target


def save_plot(fig, filename):
    target = OUTPUT_DIR / filename
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  PNG: {filename}")


def shade_truncated(ax):
    if LAST_COMPLETE_YEAR < YEAR_MAX:
        ax.axvspan(LAST_COMPLETE_YEAR + 0.5, YEAR_MAX + 0.5,
                   alpha=0.1, label="recent years: incomplete")


def two_axes(title):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig.suptitle(title)
    return fig, axes


def pool_other(df, category, n=TOP_N):
    """Pool non-top categories using complete-year counts, separately by level."""
    if df.empty:
        return df.copy()
    pooled = []
    for level, sub in df.groupby("level"):
        complete = sub[sub["year"] <= LAST_COMPLETE_YEAR]
        if complete.empty:
            complete = sub
        top = (complete.groupby(category)["n_frac"].sum().nlargest(n).index)
        out = sub.copy()
        out[category] = out[category].where(out[category].isin(top), "Other")
        pooled.append(out.groupby(["level", "year", category], as_index=False)["n_frac"].sum())
    return pd.concat(pooled, ignore_index=True)


def share_over_time(df, category):
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(index="year", columns=category, values="n_frac",
                          aggfunc="sum", fill_value=0).sort_index()
    totals = wide.sum(axis=1)
    wide = wide.loc[totals > 0].div(totals[totals > 0], axis=0).mul(100)
    if "Other" in wide.columns:
        wide = wide[[c for c in wide.columns if c != "Other"] + ["Other"]]
    return wide


def stack_100(ax, shares, title):
    if shares.empty:
        ax.text(0.5, 0.5, "No matching records", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return
    ax.stackplot(shares.index, shares.T.to_numpy(), labels=shares.columns, alpha=0.85)
    shade_truncated(ax)
    ax.set(title=title, xlabel="Year", ylabel="Share (%)", ylim=(0, 100),
           xlim=(YEAR_MIN, YEAR_MAX))
    ax.yaxis.set_major_formatter(PercentFormatter(100))


def plot_mix(data, category, title, filename):
    fig, axes = two_axes(title)
    for ax, level in zip(axes, LEVELS):
        mix = data[data["level"] == level]
        stack_100(ax, share_over_time(mix, category), f"{level.capitalize()} share")
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    save_plot(fig, filename)


def make_dating_comparison(applications, family_scope=None):
    rows = []
    for col in ("appln_filing_year", "earliest_publn_year", "earliest_filing_year"):
        if col not in applications.columns:
            print(f"[NOTICE] Dating comparison missing {col}; omitted.")
            continue
        a = applications[applications[col].between(YEAR_MIN, YEAR_MAX)]
        grouped = a.groupby(col).size().reset_index(name="n").rename(columns={col: "year"})
        grouped["series"] = f"applications by {col}"
        rows.append(grouped)
    if family_scope is not None:
        families = count_per_year(family_scope)[["year", "n"]].copy()
        families["series"] = f"families by {FAMILY_TIME_COLUMN}"
        rows.append(families)
    return pd.concat(rows, ignore_index=True)


def make_plots(volume, dating, cpc_mix, ipc_mix, countries, fields, offices, profiles):
    # 01 volume and PCT
    fig, axes = two_axes(f"{SECTOR_NAME}: patent volume by year")
    for ax, level in zip(axes, LEVELS):
        a = volume[volume["level"] == level]
        for series in ("all", "via PCT"):
            sub = a[a["series"] == series].sort_values("year")
            if not sub.empty:
                ax.plot(sub["year"], sub["n"], marker="o", ms=3, label=series)
        shade_truncated(ax)
        ax.set(title=f"{level.capitalize()}s", xlabel="Year", ylabel="Count",
               xlim=(YEAR_MIN, YEAR_MAX))
        ax.legend(loc="best")
    fig.tight_layout()
    save_plot(fig, "01_volume_per_year.png")

    # 02 different ways of dating the same selected patents
    fig, ax = plt.subplots(figsize=(11, 5))
    for series, sub in dating.groupby("series"):
        ax.plot(sub["year"], sub["n"], marker="o", ms=3, label=series)
    shade_truncated(ax)
    ax.set(title="Dating selected patent data: filing vs priority vs publication",
           xlabel="Year", ylabel="Count", xlim=(YEAR_MIN, YEAR_MAX))
    ax.legend(fontsize=8)
    save_plot(fig, "02_dating_comparison.png")

    # 03 CPC only when actually exported; otherwise an explicitly named IPC proxy plot
    if not cpc_mix.empty:
        plot_mix(pool_other(cpc_mix, "subclass"), "subclass",
                 "CPC subclass mix (selected patents)", "03_cpc_subclass_mix.png")
    if not ipc_mix.empty:
        plot_mix(pool_other(ipc_mix, "subclass"), "subclass",
                 "IPC subclass mix (not CPC)", "03_ipc_subclass_mix.png")

    # 04 applicant and inventor country distributions
    for idx, role in enumerate(("applicant", "inventor"), start=4):
        d = countries[countries["role"] == role]
        if not d.empty:
            plot_mix(pool_other(d, "ctry"), "ctry",
                     f"{role.capitalize()} country shares (known countries only)",
                     f"0{idx}_{role}_countries.png")

    # 06 technology fields and their WIPO sectors
    if not fields.empty:
        field_data = fields.copy()
        field_data["field_label"] = field_data["techn_field"].where(
            field_data["techn_field"].notna() & field_data["techn_field"].ne(""),
            "Field " + field_data["techn_field_nr"].astype(str))
        plot_mix(pool_other(field_data, "field_label"), "field_label",
                 "WIPO technology field shares", "06_technology_fields.png")

    # 07 IP5 offices (family can contribute to several offices)
    fig, axes = two_axes("Applications and selected families at IP5 offices")
    for ax, level in zip(axes, LEVELS):
        d = offices[(offices["level"] == level) & (offices["office"].isin(IP5_OFFICES))]
        for office, sub in d.groupby("office"):
            ax.plot(sub["year"], sub["n"], marker="o", ms=3, label=office)
        shade_truncated(ax)
        ax.set(title=f"{level.capitalize()} level", xlabel="Year", ylabel="Count",
               xlim=(YEAR_MIN, YEAR_MAX))
        if not d.empty:
            ax.legend(loc="best")
    fig.tight_layout()
    save_plot(fig, "07_ip5_offices.png")

    # 08 aggregate profile: overlapping categories, NOT components of a total
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = ["Units", "PCT-associated", "Granted (known)"]
    x = np.arange(len(labels))
    width = 0.35
    for i, level in enumerate(LEVELS):
        subset = profiles.loc[profiles["level"] == level]
        if subset.empty:
            continue
        row = subset.iloc[0]
        vals = [row["n"], row["n_pct"], row["n_granted"]]
        ax.bar(x + (i - 0.5) * width, vals, width, label=level.capitalize())
    ax.set_xticks(x, labels)
    ax.set(ylabel="Count", title=f"Profile through {LAST_COMPLETE_YEAR} (categories overlap)")
    ax.legend()
    fig.tight_layout()
    save_plot(fig, "08_scope_profile.png")


def coverage_report(applications, links, tls230, cpc, ipc):
    """Quantify how many selected applications have linked export records."""
    selected_ids = set(applications["appln_id"])
    sources = [
        ("TLS207 persons/applicants/inventors", links),
        ("TLS230 WIPO technology fields", tls230),
        ("TLS224 CPC classifications", cpc),
        ("TLS209 IPC classifications", ipc),
    ]
    rows = []
    for source, frame in sources:
        if frame is None:
            rows.append({"table": source, "selected_with_data": np.nan,
                         "selected_total": len(selected_ids), "coverage_pct": np.nan,
                         "status": "not exported"})
            continue
        matched = len(selected_ids & set(frame["appln_id"]))
        rows.append({"table": source, "selected_with_data": matched,
                     "selected_total": len(selected_ids),
                     "coverage_pct": round(100 * matched / len(selected_ids), 2),
                     "status": "available"})
    return pd.DataFrame(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    applications, people, links, tls230, field_names, cpc, ipc = read_inputs()
    scopes = build_scopes(applications)
    print(f"Selected patent applications: {len(applications):,}")
    print(f"Selected DOCDB families: {applications.loc[applications['docdb_family_id'] != '', 'docdb_family_id'].nunique():,}")
    print(f"Year range: {YEAR_MIN}-{YEAR_MAX}; conservative complete-year cutoff: {LAST_COMPLETE_YEAR}")
    print("Scope: selected application IDs only; not all applications in the underlying worldwide families.")
    save_csv(applications, "selected_tls201_top.csv")
    coverage = coverage_report(applications, links, tls230, cpc, ipc)
    save_csv(coverage, "data_coverage.csv")
    print("\nLinked-table coverage for the selected applications:")
    print(coverage.to_string(index=False))
    save_csv(pd.concat([_tag(s.units, s) for s in scopes], ignore_index=True), "scope_units.csv")

    volume = pd.concat([count_per_year(s).assign(series="all") for s in scopes] +
                       [count_per_year(s, only_pct=True).assign(series="via PCT") for s in scopes],
                       ignore_index=True)
    save_csv(volume, "count_per_year.csv")
    family_scope = next((s for s in scopes if s.level == "family"), None)
    dating = make_dating_comparison(applications, family_scope)
    save_csv(dating, "dating_comparison.csv")

    cpc_mix = pd.DataFrame()
    if cpc is not None:
        cpc_mix = pd.concat([fractional_by_cpc_subclass(s, applications, cpc)
                             for s in scopes], ignore_index=True)
        save_csv(cpc_mix, "fractional_by_cpc_subclass.csv")
    else:
        print("[WARNING] TLS224.csv absent: TRUE CPC subclass analysis cannot be computed.")
        for stale in ("fractional_by_cpc_subclass.csv", "03_cpc_subclass_mix.png"):
            (OUTPUT_DIR / stale).unlink(missing_ok=True)
    ipc_mix = pd.DataFrame()
    if ipc is not None:
        ipc_mix = pd.concat([fractional_by_ipc_subclass(s, applications, ipc)
                             for s in scopes], ignore_index=True)
        save_csv(ipc_mix, "fractional_by_ipc_subclass.csv")

    countries = pd.concat([fractional_by_country(s, applications, people, links, role)
                           for s in scopes for role in ("applicant", "inventor")], ignore_index=True)
    save_csv(countries, "fractional_by_country.csv")

    fields = pd.concat([fractional_by_techn_field(s, applications, tls230)
                        for s in scopes], ignore_index=True)
    fields = fields.merge(field_names, on="techn_field_nr", how="left",
                          validate="many_to_one")
    save_csv(fields, "fractional_by_techn_field.csv")

    offices = pd.concat([count_by_office(s, applications) for s in scopes], ignore_index=True)
    save_csv(offices, "count_by_office.csv")

    profiles = pd.concat([scope_profile(s) for s in scopes], ignore_index=True)
    save_csv(profiles, "scope_profile.csv")

    make_plots(volume, dating, cpc_mix, ipc_mix, countries, fields, offices, profiles)
    print("\n=== SUMMARY (complete years only) ===")
    print(profiles.to_string(index=False))
    print(f"\nAll output files: {OUTPUT_DIR}")
    if cpc is None:
        print("To obtain real CPC charts, export TLS224_APPLN_CPC as outputs/step1/TLS224.csv.")


if __name__ == "__main__":
    main()
