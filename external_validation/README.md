# Katcher’s external validation of the frozen UCI models

This experiment tests whether the UCI-trained Python and MATLAB GMMs retain useful information
on a newer retailer’s customers. The fitted weights, means, covariances and scalers come from
the published model JSON files. Katcher’s data are used only for external scoring and evaluation.

## Reproduce

Run these commands from the repository root using [the pinned Python environment](../requirements.txt)
and a compatible MATLAB Engine. Place the original UCI archive and workbook in `data/raw/`
as described in [SOURCE.md](../SOURCE.md). The scripts read the frozen model files already
included in this checkout.

```powershell
python -B external_validation/acquire.py
python -B external_validation/prepare_external.py source
python -B external_validation/prepare_external.py target
python -B external_validation/validate_external.py --release . --matlab-root '<MATLAB installation directory>'
python -B external_validation/check_resolution.py --release . --matlab-root '<MATLAB installation directory>'
python -B external_validation/report.py
```

If Python's TLS trust store cannot validate the ECB connection on Windows, download the exact ECB
URL in `acquire.py` using Windows `Invoke-WebRequest` into `external_validation/data/ecb_reference_fx.csv` and rerun
`acquire.py`. This keeps certificate verification enabled.

The forecasts use a 60-day observation interval and a 28-day outcome interval. Purchase-date
and frequency calculations use Seoul calendar dates and distinct order IDs. The Katcher’s raw
table has no verified status-code dictionary, so the outcome is a subsequent positive paid
event recorded in the data. The source-only calibration maps membership to a repeat-purchase
probability and is trained separately from the frozen GMM. Baselines use the same historical labels.

[Report](results/REPORT.md) · [Shortlist hit rates](results/top_share_results.csv) ·
[Observed repeat rates by order count](results/frequency_observations.csv) ·
[Prediction and calibration metrics](results/prediction_metrics.csv) ·
[Paired intervals](results/paired_bootstrap.csv) · [Density transfer](results/density_and_membership.csv) ·
[Component outcomes](results/component_risk_transport.csv) · [Figure](results/external_repurchasing.png)

The Katcher’s file is pinned to the Git blob listed in `acquire.py`. The input manifest records
the exact downloads used in this run. Raw transactions and customer snapshots are stored locally.
[Input manifest](results/input_manifest.json) · [Study and data availability](https://www.mdpi.com/2076-3417/14/16/7255) ·
[Raw data repository](https://github.com/msparkDev/ConcurrentBERT-Recommender/tree/aec9050721b66b67dfd4caf42487dcbf8f65d30c/data) ·
[ECB API and reference data](https://data.ecb.europa.eu/help/api/data)
