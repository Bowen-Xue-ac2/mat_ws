# UCI Online Retail empirical study

This study uses purchase records to estimate behavioral segments and posterior membership. It contains the empirical analysis code, published reports, figures, and aggregate tables.

## Reproduce

Run these commands from this directory using the Python environment versions in [requirements.txt](requirements.txt).

```powershell
python -B data_pipeline.py
python -B model_pipeline.py --workers 3
python -B model_pipeline.py --temporal
python -B visualize.py
matlab -wait -batch "verify_matlab"
python -B make_report.py
```

The original download and its extracted workbook are stored in `data/raw/`. The data-stage checks both SHA-256 digests and the archive member before reading the workbook. For an independent copy, use the download on [UCI dataset 352](https://archive.ics.uci.edu/dataset/352/online+retail), retain the original filenames, and extract the workbook byte-for-byte. See [source details](SOURCE.md).

The Python analysis covers cleaning, feature aggregation, the model grid, profiles, stability, and visuals. The MATLAB script uses Statistics and Machine Learning Toolbox to reproduce probabilities, scores, and an EM refit on the real RFM4 feature matrix. Python process workers run locally. The raw workbook and customer-level tables are regenerated locally. The checked-in results are research reports and aggregate outputs.

## Results map

| Output | Location |
|---|---|
| Research synthesis and limitations | [results/research_report.md](results/research_report.md) |
| Auditable row accounting | [results/cleaning_report.md](results/cleaning_report.md) |
| Transaction and customer EDA | [results/eda_report.md](results/eda_report.md) |
| Grid, sensitivity and temporal validation | [results/model_selection_report.md](results/model_selection_report.md) |
| Feature definitions and evidence types | [FEATURES.md](FEATURES.md) |
| Feature matrix and model inputs | results/tables/customer_features.csv (generated locally) |
| Main hard assignments and posterior membership | RFM4 assignments (generated locally) · RFM4 membership (generated locally) |
| Five-feature hard assignments and posterior membership | RFM5 assignments (generated locally) · RFM5 membership (generated locally) |
| Hard and posterior-weighted profiles | [RFM4 profiles](results/tables/rfm4_all_profiles.csv) · [RFM5 profiles](results/tables/rfm5_eligible_profiles.csv) |
| Figures | [results/figures/](results/figures/) |

Segment IDs are local to each fit. Blank cells denote unavailable values. Customer IDs are the pseudonymous identifiers distributed by UCI.
