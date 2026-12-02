"""Wave-energy competitive landscape (tutorial 11, project Step 2).
Run beside pr5.py: python pr6.py
Optional on EPO TIP: python pr6.py --export-history
For the name exercise place PATSTAT_500_label_datav4.csv beside this script.
"""
import argparse
from pathlib import Path
import re
import unicodedata
import numpy as np
import pandas as pd
from scipy.stats import linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
START, COMPLETE, END, SPLIT = 2000, 2022, 2025, 2015
PREFIXES = ("F03B13/14","F03B13/16","F03B13/18","F03B13/20","F03B13/22",
            "F03B13/24","Y02E10/30","Y02E10/32","Y02E10/38")
FORMS = set("INC INCORPORATED CORP CORPORATION CO COMPANY LTD LIMITED LLC LP PLC GMBH AG KG MBH SE SA SAS SPA SRL BV NV AB AS ASA OY OYJ KK KABUSHIKI KAISHA LTDA PTY THE AKTIENGESELLSCHAFT GESELLSCHAFT".split())


def read(path, required):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Check the input folder and previous pipeline step.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = set(required) - set(df)
    if missing:
        raise ValueError(f"{path.name} needs columns: {sorted(missing)}")
    for col in df:
        df[col] = df[col].str.strip()
    return df


def normalize(name):
    name = unicodedata.normalize("NFKC", name).upper()
    name = re.sub(r"\b(?:[A-Z]\.)+[A-Z]\.?", lambda m: m[0].replace(".", ""), name)
    words = re.findall(r"[^\W_]+", name, re.UNICODE)
    while len(words) > 1 and words[-1] in FORMS:
        words.pop()
    while len(words) > 1 and words[0] in FORMS:
        words.pop(0)
    return " ".join(words)


def kind(value):
    for token, label in (("UNIVERSITY","university"), ("COMPANY","firm"), ("GOV","government / non-profit"),
                         ("HOSPITAL","hospital"), ("INDIVIDUAL","individual")):
        if token in value.upper():
            return label
    return "unknown"


def mode(values):
    counts = values[~values.isin(["", "unknown"])].value_counts()
    return sorted(counts[counts == counts.max()].index)[0] if len(counts) else "unknown"


def metrics(links):
    x = np.sort(links.groupby("applicant").family.nunique().to_numpy())
    n = len(x)
    out = dict(applicants=n, families=links.family.nunique(), family_applicant_links=int(x.sum()))
    names = ["cr4_pct","cr8_pct","hhi","effective_applicants","cv","gini","lotka_slope","lotka_p"]
    if not n:
        return dict(out, **dict.fromkeys(names, np.nan))
    share = x / x.sum()
    hhi = sum(share**2)
    sizes, freq = np.unique(x, return_counts=True)
    fit = linregress(np.log(sizes), np.log(freq)) if len(sizes) >= 3 else None
    return dict(out, cr4_pct=100*share[-4:].sum(), cr8_pct=100*share[-8:].sum(), hhi=hhi,
                effective_applicants=1/hhi, cv=x.std(ddof=1)/x.mean() if n>1 else np.nan,
                gini=np.dot(2*np.arange(1,n+1)-n-1, share)/n,
                lotka_slope=fit.slope if fit else np.nan, lotka_p=fit.pvalue if fit else np.nan)


# def history_export(step):
#     """Run on TIP against all fields for applicant PSNs present in the export."""
#     from sqlalchemy import func
#     from epo.tipdata.patstat import PatstatClient
#     from epo.tipdata.patstat.database.models import TLS206_PERSON as P, TLS207_PERS_APPLN as R, TLS201_APPLN as A
#     people = read(step/"TLS206.csv", ["person_id","psn_id"])
#     roles = read(step/"TLS207.csv", ["person_id","applt_seq_nr"])
#     people = people[people.person_id.isin(roles.loc[pd.to_numeric(roles.applt_seq_nr,errors="coerce")>0,"person_id"])]
#     ids = sorted({int(x) for x in people.psn_id if x.isdecimal() and int(x)>0})
#     client = PatstatClient(env="PROD")
#     rows = []
#     attrs = []
#     try:
#         db = client.orm()
#         for i in range(0,len(ids),400):
#             batch = ids[i:i+400]
#             q = db.query(P.psn_id,func.min(A.earliest_filing_year).label("first_patent_year")).select_from(P).join(
#                 R,R.person_id==P.person_id).join(A,A.appln_id==R.appln_id).filter(
#                 P.psn_id.in_(batch), R.applt_seq_nr>0, A.earliest_filing_year.between(1900,END)).group_by(P.psn_id)
#             rows.append(client.df(q))
#         pids = sorted({int(x) for x in people.person_id if x.isdecimal() and int(x)>0})
#         for i in range(0,len(pids),400):
#             attrs.append(client.df(db.query(P.person_id,P.psn_name,P.psn_sector).filter(P.person_id.in_(pids[i:i+400]))))
#     finally:
#         client.close_session()
#     if not rows or not attrs:
#         raise ValueError("No applicant PSN or person IDs to query.")
#     for frames, file in [(rows,"applicant_history.csv"),(attrs,"applicant_attributes.csv")]:
#         tmp=step/(file+".tmp")
#         pd.concat(frames,ignore_index=True).to_csv(tmp,index=False)
#         tmp.replace(step/file)


def gold_scores(path):
    g=read(path,["comp","Group"])
    g=g[(g.comp!="") & (g.Group!="")].copy()
    def pairs(counts):
        return (counts*(counts-1)//2).sum()
    out=[]
    for method, labels in [("raw",g.comp),("dictionary",g.comp.map(normalize))]:
        a=g.assign(pred=labels)
        tp=pairs(a.groupby(["pred","Group"]).size())
        merged=pairs(a.groupby("pred").size())
        same=pairs(a.groupby("Group").size())
        p=tp/merged if merged else 1.0
        r=tp/same if same else 1.0
        out.append(dict(method=method,names=len(a),groups=a.pred.nunique(),true_groups=a.Group.nunique(),
                        precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0))
    return pd.DataFrame(out)


def run(root, gold):
    step=root/"step1"
    analysis=root/"patents"/"analysis"
    dest=root/"step2"
    dest.mkdir(parents=True,exist_ok=True)
    def save(df,name):
        df.to_csv(dest/(name+".csv"),index=False,encoding="utf-8-sig")

    a=read(analysis/"selected_tls201_top.csv",["appln_id","docdb_family_id"])
    units=read(analysis/"scope_units.csv",["level","unit_id","year"])
    fam=units.loc[units.level=="family",["unit_id","year"]].rename(columns={"unit_id":"family"})
    fam["year"]=pd.to_numeric(fam.year,errors="raise").astype(int)
    if fam.empty:
        raise ValueError("pr5 produced no family scope. Rerun pr3, pr4 and pr5 with the enriched TLS201 export.")
    apps=a[["appln_id","docdb_family_id"]].rename(columns={"docdb_family_id":"family"}).merge(
        fam,on="family",validate="many_to_one").drop_duplicates()
    p=read(step/"TLS206.csv",["person_id","person_ctry_code","psn_id"])
    attrs=step/"applicant_attributes.csv"
    if attrs.exists():
        extra=read(attrs,["person_id","psn_name","psn_sector"]).set_index("person_id")
        for col in ["psn_name","psn_sector"]:
            original=p[col] if col in p else pd.Series("",index=p.index)
            p[col]=original.replace("",pd.NA).fillna(p.person_id.map(extra[col])).fillna("")
    p["name"]=""
    for col in ["psn_name","doc_std_name","person_name"]:
        if col in p:
            p["name"]=p.name.mask(p.name=="",p[col])
    p["applicant"]=p.name.map(normalize)
    p["type"]=p.get("psn_sector",pd.Series("",index=p.index)).map(kind)
    r=read(step/"TLS207.csv",["appln_id","person_id","applt_seq_nr"])
    r=r[pd.to_numeric(r.applt_seq_nr,errors="coerce")>0]
    raw=apps.merge(r[["appln_id","person_id"]],on="appln_id").merge(p,on="person_id",validate="many_to_one")
    raw=raw[raw.applicant!=""].copy()
    links=raw[["family","year","applicant"]].drop_duplicates()
    if links.empty:
        raise ValueError("No selected families have named applicants. Check TLS206 and TLS207.")
    save(raw[["person_id","psn_id","name","applicant"]].drop_duplicates(),"name_mapping")
    save(links,"family_applicants")
    complete=links[links.year<=COMPLETE]
    save(pd.DataFrame([metrics(complete)]),"concentration")
    windows=pd.DataFrame([dict(start=y-2,end=y,**metrics(complete[complete.year.between(y-2,y)]))
                          for y in range(START+2,COMPLETE+1)])
    save(windows,"concentration_3year")
    group=links.groupby("applicant")
    rank=group.agg(families=("family","nunique"),first_sector_year=("year","min"),last_sector_year=("year","max"))
    rank["families_since_2015"]=links[links.year>=SPLIT].groupby("applicant").family.nunique().reindex(rank.index,fill_value=0)
    for col,label in [("type","type"),("person_ctry_code","country")]:
        rank[label]=raw.drop_duplicates(["applicant","family",col]).groupby("applicant")[col].agg(mode)
    rank["status"]=np.where(rank.first_sector_year<SPLIT,"incumbent","entrant")
    rank["first_patent_year"]=np.nan
    hist=step/"applicant_history.csv"
    if hist.is_file():
        h=read(hist,["psn_id","first_patent_year"])
        h["first_patent_year"]=pd.to_numeric(h.first_patent_year,errors="coerce")
        h=h[h.first_patent_year.between(1900,END)&~h.psn_id.isin(["","0"])]
        ids=raw[["applicant","psn_id"]].drop_duplicates().merge(h,on="psn_id",how="left",validate="many_to_one")
        years=ids.groupby("applicant").first_patent_year
        rank["first_patent_year"]=years.min().where(years.count()==years.size())
    rank=rank.sort_values(["families","applicant"],ascending=[False,True])
    save(rank.reset_index(),"all_applicants")
    save(rank.head(15).reset_index(),"top15_applicants")
    data=links.join(rank[["first_sector_year","last_sector_year","first_patent_year"]],on="applicant")
    entry=[]
    for year in range(START,END+1):
        block=data[data.year==year]
        active=block.drop_duplicates("applicant")
        n=len(active)
        new=block[block.first_sector_year==year].family.nunique()
        known=active.first_patent_year.notna() & (active.first_patent_year<=year)
        entry.append(dict(year=year,active=n,new_to_sector=(active.first_sector_year==year).sum(),
                          known_history=known.sum(),new_to_patenting_verified=(active.first_patent_year==year).sum() if known.any() else np.nan,
                          entrants_family_share_pct=100*new/block.family.nunique() if n else np.nan,
                          disappearance_pct=100*(active.last_sector_year==year).mean() if n and year<=COMPLETE-3 else np.nan))
    entry=pd.DataFrame(entry)
    save(entry,"entry_exit")
    c=read(step/"TLS224.csv",["appln_id","cpc_class_symbol"])
    c["code"]=c.cpc_class_symbol.str.upper().str.replace(r"\s+","",regex=True)
    c=c[c.code.str.startswith(PREFIXES)].copy()
    c["subfield"]=c.code.str.extract(r"^([A-Z]\d\d[A-Z]\d+/\d{2})",expand=False)
    fc=apps.merge(c,on="appln_id").dropna(subset=["subfield"]).drop_duplicates(["family","subfield"])
    past=fc[fc.year.between(2013,2017)].groupby("subfield").size()
    recent=fc[fc.year.between(2018,2022)].groupby("subfield").size()
    sub=pd.concat([past.rename("families_2013_17"),recent.rename("families_2018_22")],axis=1).fillna(0).astype(int)
    sub["growth_pct"]=100*(sub.families_2018_22/sub.families_2013_17.replace(0,np.nan)-1)
    sub["new_in_recent_period"]=sub.families_2013_17.eq(0)
    save(sub.reset_index(),"subfield_growth")
    save(sub[(sub.families_2018_22>=sub.families_2018_22.median()) & sub.growth_pct.notna()].sort_values(
        "growth_pct",ascending=False).reset_index(),"fastest_growing")
    save(pd.DataFrame([dict(selected_families=len(fam),with_named_applicant=links.family.nunique(),
                            with_sector_cpc=fc.family.nunique(),applicants=len(rank),
                            known_type=(rank.type!="unknown").sum(),known_first_patent=rank.first_patent_year.notna().sum())]),"coverage")
    if gold.exists():
        save(gold_scores(gold),"name_evaluation")
    else:
        (dest/"name_evaluation.csv").unlink(missing_ok=True)
        print(f"Name exercise skipped: supply --gold {gold.name}")
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    windows.plot(x="end",y="cr4_pct",ax=ax[0,0],ylabel="Top four share (%)",legend=False)
    windows.plot(x="end",y="hhi",ax=ax[0,1],ylabel="Herfindahl index",legend=False)
    entry.plot(x="year",y=["active","new_to_sector"],ax=ax[1,0],ylabel="Applicants")
    ax[1,1].scatter(sub.families_2018_22,sub.growth_pct)
    for code,row in sub.dropna(subset=["growth_pct"]).iterrows():
        ax[1,1].annotate(code,(row.families_2018_22,row.growth_pct),fontsize=8)
    ax[1,1].set(xlabel="Families in 2018–2022",ylabel="Growth vs 2013–2017 (%)")
    fig.savefig(dest/"competitive_landscape.png",dpi=160)
    plt.close(fig)
    # PEST uses external evidence and analyst judgement, independently of patent counts.
    save(pd.DataFrame(PEST,columns=["dimension","observation","source","implication","priority","suggested_saipem_action"]),"pest")
    print(f"Saved Step 2 in {dest}. {len(fam):,} families; {links.family.nunique():,} with named applicants.")
    print("Interpret entry as first observed in the selected cohort. Recent years are incomplete.")
    if not hist.exists():
        print("Worldwide history unavailable. Use --export-history on TIP for new-to-patenting counts.")


PEST = [
    ("Political","EU offshore renewables policy includes ocean energy.","https://energy.ec.europa.eu/topics/renewable-energy/offshore-renewable-energy_en","Opportunity: public support may enable demonstrations.","High","Check eligibility and permitting for each proposed site."),
    ("Economic","Marine renewables face high investment costs.","https://op.europa.eu/webpub/mare/eu-blue-economy-report-2025/blue-economic-sectors/marine-renewable-energy.html","Threat: project economics can constrain orders.","High","Request funded milestones and site-specific cost estimates."),
    ("Social","Moving from single devices to arrays raises questions about interactions with other ocean users.","https://tethys.pnnl.gov/publications/2024-state-science-report-chapter-9-beyond-single-marine-renewable-energy-devices","Threat: local conflicts may delay consent.","High","Consult fishing and coastal communities before fixing the site layout."),
    ("Technological","Wave-energy devices use several conversion designs at different development stages.","https://publications.jrc.ec.europa.eu/repository/bitstream/JRC139325/JRC139325_01.pdf","Opportunity: offshore installation needs differ across designs.","Medium","Compare mooring, retrieval and maintenance requirements for shortlisted devices."),
]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs",type=Path,default=BASE/"outputs")
    parser.add_argument("--gold",type=Path,default=BASE/"PATSTAT_500_label_datav4.csv")
    parser.add_argument("--export-history",action="store_true",help="On TIP, export worldwide applicant first filing years and attributes to step1.")
    args=parser.parse_args()
    if args.export_history:
        history_export(args.outputs/"step1")
    else:
        run(args.outputs,args.gold)

