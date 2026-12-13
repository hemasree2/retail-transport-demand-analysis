# Data sources (all Ireland-based, all public)

The processed daily CSVs in this folder are derived by the scripts in `code/`.
The large raw files are not bundled (size); download links below reproduce them.

## 1. IE Online Retail — `ie_online_retail_daily.csv`
- **Source:** Online Retail II, UCI Machine Learning Repository (ID 502).
- **URL:** https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
- **Irish subset:** rows where `Country == "EIRE"` (Ireland) — 17,866 transactions,
  2009-12-01 → 2011-12-08, 5 wholesale customers.
- **Processing:** daily sum of `Quantity` (units) and `Quantity×Price` (revenue),
  reindexed to a full daily calendar, 7-day moving-average smoothing (standard
  temporal aggregation for intermittent demand). `avg_price` drives the
  promotion (price-discount) feature. Built by `code/build_ireland_data.py`.

## 2. Dublin Weather — `dublin_weather.csv`
- **Source:** Open-Meteo ERA5 historical reanalysis for Dublin (53.3441, −6.2675).
- **URL:** https://archive-api.open-meteo.com/v1/archive  (daily tmax, tmin,
  precipitation, wind; 2009–2020).
- Used as the **G3 weather** exogenous group. (Met Éireann station files are an
  equivalent source; Open-Meteo was used because it returned the full window
  reliably.)

## 3. Dublin Bikes — `dublinbikes_daily.csv`
- **Source:** Smart Dublin / Dublinbikes open data (CKAN portal).
- **Dataset:** https://data.smartdublin.ie/dataset/dublinbikes-api
- **Processing:** quarterly station-status snapshots → daily "departures"
  (sum over stations of positive drops in available bikes ≈ rentals),
  Oct 2018 → Oct 2019. Built by `code/fetch_bikes_ie.py`.

## Exogenous: Irish public holidays
- `holidays.Ireland` (Python `holidays` package): New Year, St Patrick's Day,
  Easter Monday, the bank holidays, Christmas, St Stephen's Day, etc.
  Used as the **G2 holiday** group.
