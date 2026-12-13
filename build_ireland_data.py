"""Build Irish demand datasets + real Dublin weather cache.
Datasets:
  D1 IE Online Retail - daily UNITS (EIRE)
  D2 IE Online Retail - daily REVENUE EUR (EIRE)
  (D3 Dublin Bikes assembled separately by fetch_bikes_ie.py)
Weather: Open-Meteo ERA5 reanalysis for Dublin (53.3441,-6.2675), daily.
"""
import os, json, urllib.request, pandas as pd, numpy as np
OUT="data/ireland"; os.makedirs(OUT, exist_ok=True)

# ---- 1. EIRE online retail daily series ----
xls="data/ireland/raw/online_retail_II.xlsx"
print("Reading Online Retail II ...", flush=True)
frames=[]
for sh in ["Year 2009-2010","Year 2010-2011"]:
    d=pd.read_excel(xls, sheet_name=sh)
    d.columns=[str(c).strip() for c in d.columns]
    frames.append(d)
df=pd.concat(frames, ignore_index=True)
eire=df[df["Country"]=="EIRE"].copy()
eire["InvoiceDate"]=pd.to_datetime(eire["InvoiceDate"])
eire["date"]=eire["InvoiceDate"].dt.normalize()
eire["revenue"]=eire["Quantity"]*eire["Price"]
# save provenance (cast object cols to str to avoid parquet dtype error)
prov=eire.copy()
for c in prov.columns:
    if prov[c].dtype==object: prov[c]=prov[c].astype(str)
prov.to_parquet(os.path.join(OUT,"eire_transactions.parquet"), index=False)

g=eire.groupby("date").agg(units=("Quantity","sum"),
                           revenue=("revenue","sum")).sort_index()
# reindex to full daily calendar, fill gaps with 0 (no trading that day)
full=pd.date_range(g.index.min(), g.index.max(), freq="D")
g=g.reindex(full).fillna(0.0); g.index.name="date"
# clip negative net days (returns) to 0 for demand series
g["units"]=g["units"].clip(lower=0)
g["revenue"]=g["revenue"].clip(lower=0)
# daily avg price (for promo/discount signal); guard div0
g["avg_price"]=np.where(g["units"]>0, g["revenue"]/g["units"], np.nan)
g["avg_price"]=g["avg_price"].ffill().bfill()
g.to_csv(os.path.join(OUT,"ie_online_retail_daily.csv"))
print(f"EIRE daily: {len(g)} days {g.index.min().date()}..{g.index.max().date()}", flush=True)
print(f"  units  mean={g['units'].mean():.0f} median={g['units'].median():.0f}", flush=True)
print(f"  revenue mean={g['revenue'].mean():.0f}", flush=True)

# ---- 2. Real Dublin weather (Open-Meteo ERA5) ----
print("Fetching Dublin weather (Open-Meteo) ...", flush=True)
url=("https://archive-api.open-meteo.com/v1/archive?latitude=53.3441&longitude=-6.2675"
     "&start_date=2009-01-01&end_date=2020-12-31"
     "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max"
     "&timezone=Europe%2FDublin")
with urllib.request.urlopen(url, timeout=90) as r:
    j=json.load(r)
w=pd.DataFrame(j["daily"]); w["date"]=pd.to_datetime(w["time"])
w=w.rename(columns={"temperature_2m_max":"tmax","temperature_2m_min":"tmin",
                    "precipitation_sum":"precip","wind_speed_10m_max":"wind"})
w=w[["date","tmax","tmin","precip","wind"]]
w.to_csv(os.path.join(OUT,"dublin_weather.csv"), index=False)
print(f"Weather: {len(w)} days {w['date'].min().date()}..{w['date'].max().date()}", flush=True)
print("DONE build_ireland_data", flush=True)
