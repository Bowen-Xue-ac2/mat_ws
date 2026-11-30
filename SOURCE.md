# Source and evidence boundaries

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. DOI `10.24432/C5BW33`. Catalog record 352 identifies a UK-based non-store retailer and records the donation date as 2015-11-05. UCI displays no numbered release. Archive member metadata and SHA-256 hashes identify the exact retrieved bytes. [UCI catalog](https://archive.ics.uci.edu/dataset/352/online+retail) · [DOI](https://doi.org/10.24432/C5BW33)

The original `online+retail.zip` was downloaded on 2026-11-30 through the existing signed-in UCI session in Ego Lite. It contains one member, `Online Retail.xlsx`, with one sheet called `Online Retail`. Both files were preserved as read-only in the study workspace. Reproduction uses the UCI archive and the recorded hashes. The workbook spans 2010-12-01 08:26 to 2011-12-09 12:50, with no timezone in the workbook. [Official archive](https://archive.ics.uci.edu/static/public/352/online+retail.zip)

| File | Bytes | SHA-256 |
|---|---:|---|
| `online+retail.zip` | 23,715,478 | `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b` |
| `Online Retail.xlsx` | 23,715,344 | `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d` |

UCI lists the source under Creative Commons Attribution 4.0 International. Credit belongs to Daqing Chen and UCI Machine Learning Repository. The derived outputs apply documented filtering, matching, aggregation and model fitting. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Machine-readable manifest](results/source_manifest.json)

The catalog's missing-value indicator says “No.” The original workbook contains blank CustomerID and Description cells. The workbook audit governs the analysis. CustomerID and the invoice/stock codes are identifiers, so the eight worksheet columns include the catalog's modeled fields and identifiers. [Measured schema](results/tables/source_schema.csv)
