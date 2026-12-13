"""Assemble a Dublin Bikes daily-rentals series from Smart Dublin quarterly
station-status snapshots.  For each quarter: download, derive daily
'departures' (sum over stations of positive drops in available bikes ~= rentals),
append, then delete the raw file to save disk.  Pre-COVID window 2018-10..2020-01.
"""
import os, sys, subprocess, pandas as pd
BASE="data/ireland/bikes"
os.makedirs(BASE, exist_ok=True)
QUARTERS=[
 ("20181001","538/67ea095f-67ad-47f5-b8f7-044743043848/download/dublinbikes_20181001_20190101.csv"),
 ("20190101","538/538165d7-535e-4e1d-909a-1c1bfae901c5/download/dublinbikes_20190101_20190401.csv"),
 ("20190401","538/76fdda3d-d8be-441b-92dd-0ee36d9c5316/download/dublinbikes_20190401_20190701.csv"),
 ("20190701","538/305d39ac-b6a0-4216-a535-0ae2ddf59819/download/dublinbikes_20190701_20191001.csv"),
 ("20191001","538/5d23332e-4f49-4c41-b6a0-bffb77b33d64/download/dublinbikes_20191001_20200101.csv"),
]
ROOT="https://data.smartdublin.ie/dataset/33ec9fe2-4957-4e9a-ab55-c5e917c7a9ab/resource/"
def url_for(token):
    rid=token.split("/",1)[1]
    return ROOT+rid
allday={}
for tag,token in QUARTERS:
    raw=os.path.join(BASE,f"raw_{tag}.csv")
    url=url_for(token)
    print(f"[{tag}] downloading...", flush=True)
    rc=subprocess.call(["curl","-sL","--retry","3","--max-time","600","-o",raw,url])
    if rc!=0 or not os.path.exists(raw) or os.path.getsize(raw)<1_000_000:
        print(f"[{tag}] download FAILED rc={rc}", flush=True); continue
    try:
        df=pd.read_csv(raw, usecols=["STATION ID","TIME","AVAILABLE BIKES"])
    except Exception as e:
        print(f"[{tag}] read failed: {e}", flush=True); os.remove(raw); continue
    df.columns=["sid","time","bikes"]
    df["time"]=pd.to_datetime(df["time"], errors="coerce")
    df=df.dropna(subset=["time"]).sort_values(["sid","time"])
    df["delta"]=df.groupby("sid")["bikes"].diff()
    df["dep"]=(-df["delta"]).clip(lower=0)
    df["date"]=df["time"].dt.normalize()
    d=df.groupby("date")["dep"].sum()
    for k,v in d.items():
        allday[k]=allday.get(k,0.0)+float(v)
    print(f"[{tag}] +{len(d)} days  ({d.index.min().date()}..{d.index.max().date()})", flush=True)
    os.remove(raw)
s=pd.Series(allday).sort_index()
s.index.name="date"; s.name="rentals"
out=os.path.join(BASE,"dublinbikes_daily.csv")
s.to_csv(out)
print(f"DONE: {len(s)} days {s.index.min().date()}..{s.index.max().date()} -> {out}", flush=True)
print(s.describe().to_string(), flush=True)
