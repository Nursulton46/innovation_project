"""Tutorial 3: citations and regional knowledge spillovers in wave energy.
PC: python pr8.py [--cohort selected_applications.csv] [--tables enrichment_folder]
TIP: python pr8.py --export-details [--tables enrichment_folder]
Copy the completed pr8_details folder beside TLS212.csv on the PC.
Dependencies on PC: pandas numpy matplotlib geopandas (optional for maps).
"""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
KEY = ["pat_publn_id", "citn_replenished", "citn_id"]
LAYERS = "https://raw.githubusercontent.com/eurostat/Nuts2json/master/pub/v2/2021/3035/10M/"
LEVELS = ["country", "nuts2", "nuts3"]


def read(path):
    return pd.read_csv(path, dtype="string", keep_default_na=False, encoding="utf-8-sig",
                       low_memory=False).replace(r"^\s*$", pd.NA, regex=True)


def column(df, name):
    return df.get(name, pd.Series(pd.NA, index=df.index, dtype="string")).astype("string").str.strip()


def valid_ids(s):
    return s.astype("string").str.fullmatch(r"[1-9][0-9]*", na=False)


def save(frame, name, out):
    frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")


def overlay(primary, extra, key):
    if extra.empty:
        return primary
    return (extra.drop_duplicates(key).set_index(key)
            .combine_first(primary.drop_duplicates(key).set_index(key)).reset_index())


def export(folder):
    """Read-only TIP queries. Publish a supplement only after all queries finish."""
    from epo.tipdata.patstat import PatstatClient
    from epo.tipdata.patstat.database import models as m
    client = PatstatClient(env="PROD")
    db = client.orm()
    dest = folder / "pr8_details"
    if dest.exists():
        raise SystemExit(f"Completed supplement already exists: {dest}")
    work = folder / ("pr8_partial_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    work.mkdir()
    def fetch(name, model, fields, key, values):
        ids = sorted(set(pd.to_numeric(values[valid_ids(values)], errors="raise").astype(int)))
        path = work / (name + ".csv")
        pd.DataFrame(columns=fields).to_csv(path, index=False)
        for i in range(0,len(ids),400):
            query = db.query(*(getattr(model,f) for f in fields)).filter(
                getattr(model,key).in_(ids[i:i+400]))
            client.df(query).reindex(columns=fields).to_csv(path, mode="a", header=False,index=False)
        print("Exported", name, flush=True)
        return read(path)
    c = read(folder / "TLS212.csv")
    pubs = read(folder / "TLS211_publications.csv")
    pubids = pd.concat([pubs.pat_publn_id, c.pat_publn_id, c.cited_pat_publn_id])
    p = fetch("pubs",m.TLS211_PAT_PUBLN,["pat_publn_id","appln_id","publn_kind","publn_auth",
              "publn_date"],"pat_publn_id",pubids)
    fetch("origins",m.TLS212_CITATION,KEY+["citn_origin"],"pat_publn_id",c.pat_publn_id)
    appids = pd.concat([pubs.appln_id, p.appln_id, c.cited_appln_id])
    app = fetch("apps",m.TLS201_APPLN,["appln_id","docdb_family_id","appln_auth",
                "appln_filing_year","appln_filing_date"],"appln_id",appids)
    members = fetch("members",m.TLS201_APPLN,["docdb_family_id","appln_id"],
                    "docdb_family_id",app.docdb_family_id)
    links = fetch("links",m.TLS207_PERS_APPLN,["appln_id","person_id","applt_seq_nr",
                  "invt_seq_nr"],"appln_id",pd.concat([members.appln_id,appids]))
    fetch("persons",m.TLS206_PERSON,["person_id","psn_name","person_ctry_code","nuts"],
          "person_id",links.person_id)
    fetch("titles",m.TLS202_APPLN_TITLE,["appln_id","appln_title"],"appln_id",appids)
    fetch("cpc",m.TLS224_APPLN_CPC,["appln_id","cpc_class_symbol"],"appln_id",appids)
    work.rename(dest)
    print("Copy this completed folder to the PC:", dest)


def network(edges, left, right, out, name, limit):
    import matplotlib.pyplot as plt
    if edges.empty:
        return
    degree = edges.groupby(left).weight.sum().add(edges.groupby(right).weight.sum(),fill_value=0)
    nodes = degree.nlargest(limit).index
    angles = np.linspace(0,2*np.pi,len(nodes),endpoint=False)
    points = dict(zip(nodes,zip(np.cos(angles),np.sin(angles))))
    fig, ax = plt.subplots(figsize=(11,8))
    received = edges.groupby(right).weight.sum()
    for n,(x,y) in points.items():
        ax.scatter(x,y,s=70+60*np.log1p(received.get(n,0)),color="steelblue",zorder=3)
        ax.text(x*1.09,y*1.09,n,ha="center",fontsize=7)
    for a,b,w in edges[[left,right,"weight"]].itertuples(index=False,name=None):
        if a in points and b in points and a!=b:
            ax.annotate("",points[b],points[a],arrowprops=dict(arrowstyle="->",color="slategray",
                        lw=.6+np.log1p(w),alpha=.65,shrinkA=6,shrinkB=6,connectionstyle="arc3,rad=.08"))
    ax.set(xlim=(-1.4,1.4),ylim=(-1.18,1.18),aspect="equal")
    ax.set_title(name.replace("_"," ")+" · citing → cited")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / (name+".png"),dpi=160)
    plt.close(fig)


def classify_origin(values):
    origins = set(values)
    if "APP" in origins:
        return "applicant"
    return "unknown" if "UNKNOWN" in origins else "other_origin"


def tutorial30(app, focal, p, c, people, tables, cpc, out):
    pub = p.set_index("pat_publn_id")
    c = c.copy()
    c["source"] = c.pat_publn_id.map(pub.appln_id)
    c["target"] = c.cited_pat_publn_id.map(pub.appln_id)
    direct = column(c,"cited_appln_id")
    c["target"] = c.target.fillna(direct.where(~valid_ids(c.cited_pat_publn_id) & valid_ids(direct)))
    c["origin"] = column(c,"citn_origin").fillna("unknown").str.upper()
    citedpub = valid_ids(c.cited_pat_publn_id)
    backward = c[c.source.isin(focal.index) & (citedpub | c.target.notna())].copy()
    backward["document"] = ("pub:"+backward.cited_pat_publn_id).where(
        valid_ids(backward.cited_pat_publn_id),"app:"+backward.target)
    backward["kind"] = backward.pat_publn_id.map(column(pub,"publn_kind"))
    backward["artificial"] = pd.to_numeric(backward.cited_pat_publn_id,errors="coerce").ge(900000001)
    save(backward,"backward_records",out)
    save(backward.groupby(["source","kind"],dropna=False).document.nunique().rename(
        "distinct_references").reset_index(),"references_by_publication_kind",out)
    save(backward.groupby("origin").size().rename("records").reset_index(),"citation_origins",out)
    cat = tables("TLS215")
    if not cat.empty:
        save(backward[KEY+["source","document"]].merge(cat,on=KEY).drop_duplicates(),
             "citation_categories",out)
    fwd = c[c.target.isin(focal.index)].copy()
    fwd["office"] = fwd.pat_publn_id.map(column(pub,"publn_auth"))
    fwd = fwd[(fwd.office=="EP") & fwd.source.notna() & (fwd.source!=fwd.target)].copy()
    fwd["date"] = pd.to_datetime(fwd.pat_publn_id.map(column(pub,"publn_date")),errors="coerce")
    first = fwd.groupby("target").date.min()
    stats = focal.copy()
    stats["backward_documents"] = backward.groupby("source").document.nunique().reindex(stats.index,fill_value=0)
    stats["observed_ep_citing_apps"] = fwd.groupby("target").source.nunique().reindex(stats.index,fill_value=0)
    stats["first_ep_citation"] = first
    lag = (stats.first_ep_citation-pd.to_datetime(column(stats,"appln_filing_date"),errors="coerce")).dt.days
    stats["days_to_first"] = lag.where(lag>=0)
    npl = c[c.source.isin(focal.index)&column(c,"cited_npl_publn_id").fillna("0").ne("0")].copy()
    npl = npl[["source","cited_npl_publn_id"]].drop_duplicates()
    detail = tables("TLS214")
    if not detail.empty:
        npl = npl.merge(detail,left_on="cited_npl_publn_id",right_on="npl_publn_id",how="left")
    yr = pd.to_numeric(column(npl,"npl_publn_date").str[:4],errors="coerce")
    fallback = column(npl,"npl_biblio").str.extract(r"\b((?:18|19|20)\d{2})\b",expand=False)
    npl["npl_year"] = yr.where(yr.between(1800,2100)).fillna(pd.to_numeric(fallback,errors="coerce"))
    npl["year"] = npl.source.map(stats.year)
    npl["age_years"] = npl.year-npl.npl_year
    save(npl,"non_patent_literature",out)
    stats["cites_npl"] = stats.index.isin(npl.source)
    save(stats.reset_index(),"application_citations",out)
    annual = stats.groupby("year").agg(applications=("year","size"),npl_share=("cites_npl","mean"),
                              mean_days_to_first=("days_to_first","mean"),valid_lags=("days_to_first","count"))
    annual["median_npl_age"] = npl.groupby("year").age_years.median()
    save(annual.reset_index(),"citations_by_year",out)
    if not fwd.empty:
        star = fwd.groupby("target").source.nunique().idxmax()
        citers = fwd[fwd.target==star][["source","target"]].drop_duplicates().copy()
        citers["citing_title"] = citers.source.map(column(app,"appln_title"))
        citers["cited_title"] = citers.target.map(column(app,"appln_title"))
        if not cpc.empty:
            classes = cpc.assign(cls=column(cpc,"cpc_class_symbol").str[:3]).dropna(subset=["cls"])
            citers["citing_cpc_classes"] = citers.source.map(classes.groupby("appln_id").cls.agg(
                lambda s:", ".join(sorted(set(s)))))
        save(citers,"most_cited_and_citers",out)
    pairs = backward.dropna(subset=["target"]).query("source != target").groupby(["source","target"]).origin.agg(
        classify_origin
    ).rename("group").reset_index()
    names = people[people.applt_seq_nr.eq("1")].drop_duplicates("appln_id").set_index("appln_id").firm
    inside = pairs[pairs.target.isin(focal.index) & pairs.group.eq("applicant")].copy()
    inside["citing_firm"] = inside.source.map(names)
    inside["cited_firm"] = inside.target.map(names)
    save(inside,"internal_applicant_citations",out)
    network(inside.assign(weight=1),"source","target",out,"patent_network",60)
    firms = inside.groupby(["citing_firm","cited_firm"]).size().rename("weight").reset_index()
    save(firms,"firm_citations",out)
    top = names.reindex(focal.index).value_counts().head(10).index
    network(firms[firms.citing_firm.isin(top)&firms.cited_firm.isin(top)],"citing_firm","cited_firm",
            out,"firm_network",10)
    save(pd.DataFrame({"backward_records":[len(backward)], "resolved_targets":[backward.target.notna().sum()],
          "with_origin":[backward.origin.ne("UNKNOWN").sum()],"artificial_records":[backward.artificial.sum()],
          "incoming_records":[c.target.isin(focal.index).sum()],
          "incoming_with_source_and_office":[(c.target.isin(focal.index)&c.source.notna()&
                   c.pat_publn_id.map(column(pub,"publn_auth")).notna()).sum()]}),"coverage",out)
    across = firms[firms.citing_firm.ne(firms.cited_firm)]
    firm_summary = pd.DataFrame({"applications": names.reindex(focal.index).value_counts(),
        "outgoing_other_firms": across.groupby("citing_firm").weight.sum(),
        "incoming_other_firms": across.groupby("cited_firm").weight.sum(),
        "self_citations": firms[firms.citing_firm.eq(firms.cited_firm)].groupby("citing_firm").weight.sum()
    }).fillna(0).astype(int)
    save(firm_summary.rename_axis("firm").reset_index(),"firm_summary",out)
    # A direct application reference can remain useful without a publication.
    # Regional analysis excludes artificial cited documents, as in notebook 31.
    real = backward[~backward.artificial & backward.target.notna() & backward.source.ne(backward.target)]
    geographic_pairs = real.groupby(["source","target"]).origin.agg(classify_origin).rename("group").reset_index()
    return geographic_pairs, names


def load_shapes(args):
    if args.no_maps:
        return {}
    try:
        import geopandas as gpd
        shapes = {}
        for level in ("nuts2","nuts3"):
            name = "nutsrg_"+level[-1]+".json"
            path = args.geo/name
            df = gpd.read_file(path if path.is_file() else LAYERS+name)
            shapes[level] = df.rename(columns={"id":"code"}).set_index("code").set_crs(3035,allow_override=True)
        return shapes
    except Exception as exc:
        print("Map layers unavailable; country analysis continues. To enable NUTS maps and distances,"
              " supply nutsrg_2.json and nutsrg_3.json from Eurostat Nuts2json 2021/3035/10M via --geo.",exc)
        return {}


def inventor_locations(people, app, shapes):
    inv = people[pd.to_numeric(people.invt_seq_nr,errors="coerce").gt(0)].drop_duplicates(
        ["appln_id","person_id"]).copy()
    inv["seq"] = pd.to_numeric(inv.invt_seq_nr)
    inv["country"] = column(inv,"person_ctry_code")
    code = column(inv,"nuts").str.upper()
    for level in LEVELS[1:]:
        size = int(level[-1])+2
        region = code.str[:size]
        inv[level] = region.where(region.isin(shapes[level].index)) if shapes else pd.NA
    # Choose the best available member once per family; on ties use the application itself.
    quality = inv.groupby("appln_id").nuts2.count().rename("located")
    candidates = quality.to_frame().join(app.docdb_family_id).reset_index().sort_values(
        ["located","appln_id"],ascending=[False,True])
    best = candidates[valid_ids(candidates.docdb_family_id)].drop_duplicates("docdb_family_id").set_index("docdb_family_id")
    donor = app.docdb_family_id.map(best.appln_id)
    use_family = donor.map(quality).gt(app.index.to_series().map(quality).fillna(-1))
    member = app.index.to_series().where(~use_family,donor).rename("inventor_member")
    loc = member.to_frame()
    for level in LEVELS:
        counts = inv.groupby(["appln_id",level]).seq.agg(["size","min"]).reset_index().sort_values(
            ["size","min",level],ascending=[False,True,True])
        mode = counts.drop_duplicates("appln_id").set_index("appln_id")[level]
        loc[level] = member.map(mode)
    return inv,loc


def geography(app,focal,pairs,people,names,shapes,out):
    inv,loc = inventor_locations(people,app,shapes)
    pool = focal[["year"]].join(loc)
    pool["first_applicant"] = pool.index.map(names)
    owners = people[people.applt_seq_nr.eq("1")].drop_duplicates("appln_id").set_index("appln_id")
    pool["applicant_country"] = pool.index.map(column(owners,"person_ctry_code"))
    save(pool.reset_index(),"inventor_locations",out)
    reg = pool.reset_index()[["appln_id","inventor_member","first_applicant"]].merge(
        inv.rename(columns={"appln_id":"inventor_member"}),on="inventor_member")
    for level in LEVELS:
        counts = reg.groupby([level,"first_applicant"]).appln_id.nunique().rename("applications").reset_index()
        save(counts.sort_values("applications",ascending=False),"applicants_by_"+level,out)
    fam = app.docdb_family_id
    a,b = pairs.source.map(fam),pairs.target.map(fam)
    geo = pairs[valid_ids(a)&valid_ids(b)&a.ne(b)&pairs.target.map(app.year).notna()].copy()
    save(pd.DataFrame({
        "resolved_distinct_application_pairs":[len(pairs)],
        "both_families_known":[(valid_ids(a)&valid_ids(b)).sum()],
        "same_family_pairs":[(valid_ids(a)&valid_ids(b)&a.eq(b)).sum()],
        "eligible_cross_family_pairs":[len(geo)],
        "focal_applications":[len(pool)],
        "focal_with_inventor_country":[pool.country.notna().sum()],
        "focal_with_nuts2":[pool.nuts2.notna().sum()],
        "nuts2021_layers_loaded":[bool(shapes)]}),"geography_coverage",out)
    geo["year"] = geo.source.map(focal.year)
    geo = geo.join(loc[LEVELS].add_suffix("_citing"),on="source").join(
        loc[LEVELS].add_suffix("_cited"),on="target")
    save(geo,"located_citations",out)
    results = []
    for level in LEVELS:
        shares = pool.dropna(subset=[level]).groupby("year")[level].value_counts(normalize=True)
        for group in ["applicant","other_origin"]:
            sub = geo[geo.group==group].dropna(subset=[level+"_citing",level+"_cited","year"])
            keys = pd.MultiIndex.from_arrays([sub.year,sub[level+"_cited"]])
            obs = sub[level+"_citing"].eq(sub[level+"_cited"]).mean()
            chance = shares.reindex(keys,fill_value=0).mean()
            results.append((level,group,len(sub),obs,chance))
    local = pd.DataFrame(results,columns=["level","origin","located_pairs","observed","same_year_chance"])
    save(local,"localisation",out)
    flows = geo.groupby(["group","nuts2_cited","nuts2_citing"]).size().rename("citations").reset_index()
    save(flows,"regional_flows",out)
    import matplotlib.pyplot as plt
    available = local[local.located_pairs.gt(0)]
    if not available.empty:
        ax = available.set_index(["level","origin"])[["observed","same_year_chance"]].plot.bar(rot=25)
        ax.set(ylabel="Share",ylim=(0,1),title="Inventor localisation vs same-year benchmark")
        ax.figure.tight_layout()
        ax.figure.savefig(out/"localisation.png",dpi=160)
        plt.close(ax.figure)
    if not shapes:
        return
    for level in LEVELS[1:]:
        layer = shapes[level]
        counts = reg.groupby(level).appln_id.nunique().sort_values(ascending=False)
        save(counts.rename("applications").reset_index(),"inventors_by_"+level,out)
        if counts.empty:
            continue
        display = layer.assign(applications=counts).copy()
        ax = display.plot(column="applications",legend=True,cmap="Blues",missing_kwds={"color":"lightgrey"})
        ax.set(xlim=(2600000,6000000),ylim=(1420000,4650000),title="Applications by inventor region · "+level)
        ax.axis("off")
        ax.figure.savefig(out/("inventors_"+level+".png"),dpi=160)
        plt.close(ax.figure)
        if level=="nuts2":
            hub = counts.index[0]
            save(flows[(flows.nuts2_citing==hub)|(flows.nuts2_cited==hub)].assign(hub=hub),"hub_flows",out)
            points = layer.representative_point()
            for group, groupflows in flows.groupby("group"):
                ax = layer.plot(color="lightgrey",edgecolor="white",linewidth=.2)
                ax.set(xlim=(2600000,6000000),ylim=(1420000,4650000),title=group+" · cited → citing (top 90 flows)")
                for r in groupflows.nlargest(90,"citations").itertuples():
                    p,q = points[r.nuts2_cited],points[r.nuts2_citing]
                    if p.equals(q):
                        ax.scatter(p.x,p.y,s=8*np.log1p(r.citations),color="navy")
                    else:
                        ax.annotate("",(q.x,q.y),(p.x,p.y),arrowprops=dict(arrowstyle="->",alpha=.6,
                                    lw=.5+np.log1p(r.citations),connectionstyle="arc3,rad=.15"))
                ax.axis("off")
                ax.figure.savefig(out/("flows_"+group+".png"),dpi=160)
                plt.close(ax.figure)
    points = shapes["nuts3"].representative_point()
    data = geo[geo.group=="applicant"].dropna(subset=["nuts3_citing","nuts3_cited","year"])
    def bands(origin,targets):
        dist = np.hypot(points.loc[targets].x.to_numpy()-points[origin].x,
                        points.loc[targets].y.to_numpy()-points[origin].y)/1000
        return np.where(np.asarray(targets)==origin,0,1+np.searchsorted([100,300,600],dist))
    obs,expected = np.zeros(5),np.zeros(5)
    for (year,origin),s in data.groupby(["year","nuts3_cited"]):
        yrpool = pool.loc[pool.year.eq(year),"nuts3"].dropna()
        obs += np.bincount(bands(origin,s.nuts3_citing),minlength=5)
        expected += len(s)*np.bincount(bands(origin,yrpool),minlength=5)/len(yrpool)
    decay = pd.DataFrame({"band":["same NUTS3","other ≤100 km","100–300 km","300–600 km",">600 km"],
                          "pairs":obs.astype(int),"observed":obs/max(1,len(data)),
                          "same_year_chance":expected/max(1,len(data))})
    if data.empty:
        decay[["observed","same_year_chance"]]=np.nan
    save(decay,"distance_decay",out)
    if not data.empty:
        ax = decay.set_index("band")[["observed","same_year_chance"]].plot.bar(rot=20)
        ax.set(ylabel="Share",title="Applicant citation distance vs same-year benchmark")
        ax.figure.tight_layout()
        ax.figure.savefig(out/"distance_decay.png",dpi=160)
        plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables",type=Path,help="Folder containing the PR1 TLS CSV files")
    parser.add_argument("--cohort",type=Path,help="Application IDs from PR4; default: step1 candidates")
    parser.add_argument("--output",type=Path,default=BASE/"outputs/tutorial3")
    parser.add_argument("--geo",type=Path,default=BASE/"data/nuts2021")
    parser.add_argument("--no-maps",action="store_true",help="Offline country-level geography only")
    parser.add_argument("--export-details",action="store_true",help="Run on EPO TIP for endpoint and family data")
    args = parser.parse_args()
    if args.tables is None:
        choices = sorted(p.parent for p in (BASE/"outputs").rglob("TLS212.csv")
                         if (p.parent/"TLS211_publications.csv").exists())
        if not choices:
            parser.error("Place the enrichment folder under outputs or pass --tables PATH.")
        args.tables = choices[-1]
    print("Enrichment folder:", args.tables)
    if args.export_details:
        export(args.tables)
        return
    import matplotlib
    matplotlib.use("Agg")
    def table(name):
        p = args.tables/(name+".csv")
        return read(p) if p.is_file() else pd.DataFrame()
    def extra(name):
        return table("pr8_details/"+name)
    candidate = BASE/"outputs/step1/wave_energy_patents.csv"
    cohort_path = args.cohort or candidate
    cohort = read(cohort_path)
    app = overlay(table("TLS201"),read(candidate) if candidate.exists() else cohort,"appln_id")
    app = overlay(app,cohort,"appln_id")
    app = overlay(app,extra("apps"),"appln_id")
    app = overlay(app,extra("members"),"appln_id")
    app = overlay(app,extra("titles"),"appln_id").set_index("appln_id")
    app["docdb_family_id"] = column(app,"docdb_family_id")
    app["year"] = pd.to_numeric(column(app,"appln_filing_year"),errors="coerce").fillna(
        pd.to_numeric(column(app,"appln_filing_date").str[:4],errors="coerce"))
    app["year"] = app.year.where(app.year.between(1800,2100))
    if "appln_auth" not in app:
        parser.error("EP selection requires appln_auth. Run --export-details on TIP.")
    focal = app[app.index.isin(cohort.appln_id)&column(app,"appln_auth").eq("EP")&app.year.between(2000,2022)]
    if focal.empty:
        parser.error("No EP applications filed in 2000–2022 match the cohort. Check metadata and --cohort.")
    out = args.output/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"{len(focal):,} EP applications (2000–2022) from {cohort_path}. Results: {out}",flush=True)
    p = overlay(table("TLS211_publications"),extra("pubs"),"pat_publn_id")
    c = table("TLS212").drop_duplicates(KEY)
    origins = extra("origins")
    if not origins.empty:
        c = c.drop(columns="citn_origin",errors="ignore").merge(origins.drop_duplicates(KEY),on=KEY,how="left")
    links = pd.concat([table("TLS207"),extra("links")]).drop_duplicates(["appln_id","person_id"])
    people = overlay(table("TLS206"),extra("persons"),"person_id")
    people["firm"] = column(people,"psn_name").fillna(column(people,"doc_std_name")).fillna(column(people,"person_name"))
    people = links.merge(people,on="person_id",how="left")
    cpc = pd.concat([table("TLS224"),extra("cpc")]).drop_duplicates()
    pairs,names = tutorial30(app,focal,p,c,people,table,cpc,out)
    shapes = load_shapes(args)
    geography(app,focal,pairs,people,names,shapes,out)
    print("Coverage and scope:")
    print(read(out/"coverage.csv").to_string(index=False))
    if not (args.tables/"pr8_details").is_dir():
        print("Existing-export analysis. External endpoints, origins and family-member addresses may be incomplete."
              " Run --export-details on TIP for the full comparison.")
    print("Open",out/"localisation.csv")

if __name__=="__main__":
    main()
