# Data sources, licences and provenance

## 1. Eurostat — new passenger cars by type of motor energy

- Dataset code: `road_eqr_carpda`.
- Eurostat Data Browser: <https://ec.europa.eu/eurostat/databrowser/view/road_eqr_carpda/default/table?lang=en>
- Dissemination API: <https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/road_eqr_carpda?format=JSON&lang=EN>
- Time coverage in the archived extract: 2013–2025.
- Included file: `data/raw/eurostat_road_eqr_carpda_custom_2026-11-15.xlsx`.
- Provenance: custom Eurostat download inspected in the earlier analysis session. The file contains a total sheet, broad parent fuel categories, and detailed motor-energy sheets.
- The extract contains 416 rows with the empty geography labels `:` or `Special value`; these are retained with missing geography keys and reported in the quality table rather than mapped to a country.
- Licence: Eurostat data may be reused free of charge, including commercially, under the Commission's reuse policy (Decision 2011/833/EU; Creative Commons Attribution 4.0, CC BY 4.0), provided the source is acknowledged: <https://ec.europa.eu/eurostat/about-us/policies/copyright>. Cite Eurostat and the dataset code in the paper.

## 2. European Environment Agency — vehicle-level CO₂ monitoring data

- EEA data hub: <https://www.eea.europa.eu/en/datahub/datahubitem-view/fa8b1229-3db6-495d-b18e-9c9b3267c02b>
- Official 2024 final metadata record: <https://doi.org/10.2909/5018ec17-2348-4c92-8761-6f2377bbd1c0>
- Discodata SQL endpoint: <https://discodata.eea.europa.eu/sql>
- EEA describes the source table as `[CO2Emission].[latest].[co2cars]`; filter by year and by `status='F'` (final) or `status='P'` (provisional) to avoid combining both versions.
- Included files: `data/raw/eea_fr_2015_final.csv`, `data/raw/data_2016_fr.csv`, and `data/raw/data2024fr_extract.csv.gz`.
- The original French 2024 final file (`data2024fr.csv`, about 434 MB) is above GitHub's 100 MB limit and is not versioned. `scripts/make_2024_extract.py` rebuilds the committed extract from it: every row, only the 20 columns used by the code, values copied as text, gzip-compressed (about 24 MB). To rebuild it, download the French 2024 final-status file from the EEA data hub above, save it as `data/raw/data2024fr.csv` and run `python scripts/make_2024_extract.py`.
- All three are French final-status vehicle-level files and are now reprocessed directly from raw rows. The main fields include the registration weight `r`, fuel and fuel-mode fields `Ft`/`Fm`, NEDC and WLTP CO2, mass, power, displacement, make and commercial name.
- The 2024 CSV uses quoted type values that contain commas. A standards-compliant CSV reader keeps these values in one field. Physical lines that naïvely split into 38 pieces are not malformed records; the header and parsed records have 37 columns.
- Licence: EEA data and products may be reused free of charge, including commercially, provided the source is acknowledged (EEA reuse policy; datasets published under Creative Commons Attribution 4.0, CC BY 4.0): <https://www.eea.europa.eu/en/legal-notice>.

## 3. European Environment Agency — SDG indicator 13.31

- Indicator: average CO₂ emissions per kilometre from new passenger cars.
- Data product identifier: `13_31`.
- DOI: <https://doi.org/10.2909/d3f32b6f-d06d-4a00-82d6-53e9a4cbcf13>
- Included file: `data/raw/eea_sdg_13_31_2000-2025_provisional.csv`.
- Licence: as for other EEA products (CC BY 4.0, source acknowledgement required).
- EEA metadata notes a change from NEDC to WLTP. The 2017–2019 NEDC observations were converted to WLTP-equivalent values using 2020 data; 2020 onward uses WLTP. The 2025 observation is provisional. These flags and the protocol transition must be respected in interpretation.

## 4. Course requirements

- Advanced Data Analytics, HEC Lausanne, Autumn 2026 — Requirements for the Semester Project (provided course document).
- The project paper must use SIAM article style, have about 10 pages (at least 8 excluding references), and include the specified sections. The public GitHub repository must contain reproducible code, data or data-retrieval instructions, and an approximately 15-minute presentation recording or link.
- Generative AI assistance must be declared in the paper appendix; the student remains responsible for the work and must be able to explain it.

## Citation notes

Cite the source in the text/table note whenever a dataset contributes to a result. All EEA results are recomputed from the vehicle-level final files. Do not cite the EEA SDG indicator as if it were the same thing as the 2015 vehicle-level file: they are related but distinct products.

## 5. Relevant literature consulted for the working paper

- Zhou, X. and Kuosmanen, T. (2020), “What drives decarbonization of new passenger cars?”, *European Journal of Operational Research*, 284(3), 1043–1057. DOI: <https://doi.org/10.1016/j.ejor.2020.01.018>. The article develops a decomposition of average new-car CO₂ changes into technology, choice, attributes and fuel-mix components.
- Weiss, M., Irrgang, L., Kiefer, A. T., Roth, J. R. and Helmers, E. (2020), “Mass- and power-related efficiency trade-offs and CO₂ emissions of compact passenger cars”, *Journal of Cleaner Production*, 243, 118326. DOI: <https://doi.org/10.1016/j.jclepro.2019.118326>. The article motivates inclusion of vehicle mass and engine power.
