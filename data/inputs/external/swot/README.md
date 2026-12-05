# NASA SWOT Hydrocron River Reach Timeseries (2023–2026)

Downloaded on `2026-12-05` via open NASA PO.DAAC Hydrocron API (`https://soto.podaac.earthdatacloud.nasa.gov/hydrocron/v1/timeseries`, no auth required).
SWORD `reach_id`s resolved directly from SWORD v17c vector tiles (`https://www.swordexplorer.com/`).

Parameters: `feature=Reach`, `start_time=2023-01-01T00:00:00Z`, `end_time=2026-11-30T00:00:00Z`, `output=csv`, `fields=reach_id,time_str,wse,width,reach_q`.

| File | River / Location | SWORD `reach_id` | Nav 2026 obs (all / `q<=1`) |
|---|---|---|---:|
| `yana_nizhneyansk_delta_35121100325.csv` | Yana — Nizhneyansk delta | `35121100325` | 46 / 23 |
| `yana_ust_kuyga_1_35121500161.csv` | Yana — Ust-Kuyga (reach 1) | `35121500161` | 51 / 43 |
| `yana_ust_kuyga_2_35121500181.csv` | Yana — Ust-Kuyga (reach 2) | `35121500181` | 45 / 33 |
| `indigirka_belaya_gora_1_35141900131.csv` | Indigirka — Belaya Gora (1) | `35141900131` | 43 / 21 |
| `indigirka_belaya_gora_2_35141900151.csv` | Indigirka — Belaya Gora (2) | `35141900151` | 43 / 24 |
| `indigirka_chokurdakh_35141500041.csv` | Indigirka — Chokurdakh | `35141500041` | 53 / 22 |
| `tunguska_tura_downstream_32227000111.csv` | N. Tunguska — Tura (below Kochechum) | `32227000111` | 38 / 34 |
| `tunguska_tura_upstream_32229100011.csv` | N. Tunguska — Tura (above Kochechum) | `32229100011` | 38 / 32 |
| `tunguska_kislokan_32229100231.csv` | N. Tunguska — Kislokan | `32229100231` | 37 / 29 |

Filter recommendations: exclude `time_str == "no_data"`, `wse <= -1e6`, and use `reach_q in (0, 1)` for validation.
