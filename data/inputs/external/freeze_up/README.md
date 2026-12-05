# Historical River Ice Phenology Datasets (NSIDC G01187 & G01377)

Downloaded on `2026-12-05` without authentication from NSIDC NOAA open HTTPS archives.

## Sources & Citations
1. **NSIDC G01187**: Vuglinsky, V. (2000). *Russian River Ice Thickness and Duration, Version 1*. NSIDC, `https://doi.org/10.7265/N5J10129`, open archive `https://noaadata.apps.nsidc.org/NOAA/G01187/`.
   - `nsidc_g01187_stations.txt` — station metadata (50 northern Russian hydrological gauges).
   - `nsidc_g01187_ice.69.txt` — Yana – Yubileynaya (`70°45'N, 136°05'E`, hydro years 1945–1992).
   - `nsidc_g01187_ice.70.txt` — Indigirka – Vorontsovo (`69°34'N, 147°32'E`, hydro years 1937–1992).
   - `nsidc_g01187_ice.55.txt` — Yenisei – Igarka (`67°26'N, 86°29'E`, hydro years 1936–1989).
   - `nsidc_g01187_parsed_yana_indigirka_enisey.csv` — cleaned CSV (158 rows) converting hydrological year `YYYY` autumn dates to true calendar year `YYYY-1` (verified against G01377).
2. **NSIDC G01377**: Benson, B., Magnuson, J., & Sharma, S. (2000, updated 2023). *Global Lake and River Ice Phenology Database, Version 1*. Open archive `https://noaadata.apps.nsidc.org/NOAA/G01377/`.
   - `nsidc_g01377_siberian_rivers.csv` — subset for `VSV93` (Yana–Yubileynaya), `VSV55` (Yenisei–Igarka), `VSV63` (Lena–Kusur), `VSV59`/`VSV60` (Kolyma).
