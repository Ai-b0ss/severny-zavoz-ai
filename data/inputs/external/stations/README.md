# External Station & Reanalysis Wind Data (Aug 24 – Sep 3, 2026)

Downloaded on `2026-12-05` for verification of the August 28–29, 2026 Yana bar storm (`42 m/s` gusts per FBU "Administration of Lena Basin").

## Sources
1. **Ogimet WMO SYNOP** (`https://www.ogimet.com/cgi-bin/getsynop?block=<WMO>&begin=202608240000&end=202609032359`, no API key required):
   - Raw 3-hourly `AAXX` messages: `ogimet_synop_<wmo>_<name>_20260824_20260903.txt`
   - Combined parsed CSV: `ogimet_yana_region_20260824_20260903.csv`
   - Active stations: `21636` Mys Kigilyakh (peak 21 m/s sustained, **30 m/s gusts**, 300° NW, 988.7 hPa on 2026-08-28 03Z), `21946` Chokurdakh (15 / **24 m/s**, 290–310° NW), `21824` Tiksi (15 / **21 m/s**, 280° WNW), `21821` Bykov Mys (12 / 18 m/s, 310–330° NW), `21937` Ust-Kuyga (6 / 11 m/s), `21931` Yubileynaya (5 m/s, no gust groups, 50% `NIL=`). `21647` Mys Shalaurova had 0 messages.
2. **Open-Meteo Archive API** (`https://archive-api.open-meteo.com/v1/archive`, `wind_speed_unit=ms`):
   - `openmeteo_era5_yana_bar_71.44_136.17_20260824_20260903.json`: `models=era5`, peak `2026-08-28` = `16.29 m/s` sustained, **`24.1 m/s` gusts**, `301°` NW (#1 gust day across Jun–Oct 2015–2026).
   - `openmeteo_era5_yana_sea_bar_71.65_136.20_20260824_20260903.json`: offshore bar grid cell (identical ERA5 cell).
   - `openmeteo_era5_land_*.json`: `models=era5_land` returns `null` for marine/coastal bar coordinates (`wind_gusts_10m` unavailable in ERA5-Land).

## Unavailable Sources (Checked 2026-12-05)
- **Meteostat Bulk** (`bulk.meteostat.net/v2/hourly/2026/*.csv.gz`): files end at `2026-03-29`.
- **NOAA Global Hourly / ISD** (`ncei.noaa.gov/data/global-hourly/access/2026/`): retired in Aug 2025 (`isd-history.csv` ends `20250824`).
- **rp5.ru**: requires interactive JS session; shares the same underlying WMO SYNOP feed as Ogimet.
