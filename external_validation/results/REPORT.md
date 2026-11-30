# External validation on Katcher’s 2023 transactions

## Result

The frozen GMM separates some of the repeat-purchase risk, but ranks customers less accurately than the frequency-only baseline on the full external sample.

On 35,960 active-at-cutoff customers, the MATLAB GMM plus source-only
component risks gives AUC **0.729**, compared with
**0.742** for frequency alone and **0.711**
for recency and frequency. The AUC delta versus frequency is -0.013
(95% paired bootstrap [-0.017, -0.010]); versus recency
and frequency it is +0.018
([+0.013, +0.024]).
Its mean predicted repeat probability is **37.1%**.
The observed share is **20.8%**.
Its average precision is 0.375 versus 0.475
for frequency alone, and its Brier score is 0.1698 versus
0.1676.

On the ISD-eligible cohort, the five-feature MATLAB GMM has AUC
**0.599**, versus **0.638** for
recency and frequency evaluated on those same customers. The paired AUC delta is
-0.039 ([-0.056, -0.021]).
Result tables also cover the four-feature model on that same eligible cohort.

## Repeat buying among shortlisted customers

| Share selected | GMM (MATLAB) | Historical order count | Random selection |
| --- | --- | --- | --- |
| 10% | 41.3% | 64.2% | 20.8% |
| 20% | 41.3% | 51.4% | 20.8% |
| 40% | 37.3% | 36.5% | 20.8% |

The table uses actual 28-day repeat outcomes. If the cutoff falls inside a score tie, the
hit rate averages over uniform selection within that tie. The historical-order rule ranks by
the number of distinct orders over the preceding 60 days. The UCI frequency-only logistic
baseline preserves that order and maps it to probabilities.

Both GMM implementations gave the same highest score to 12,163 customers who had
placed two or more orders. Both the top 10% and the top 20% cuts fall within this group.
The observed repeat rate rises with historical order count within the group.

| Prior orders | Customers | Customers who paid again | Repeat rate |
| --- | --- | --- | --- |
| 1 | 23797 | 2451 | 10.3% |
| 2 | 5689 | 1522 | 26.8% |
| 3 | 2374 | 950 | 40.0% |
| 4+ | 4100 | 2554 | 62.3% |

## What was frozen and what was estimated

The UCI GMMs’ parameters and preprocessing were loaded from [the published release](https://github.com/Bowen-Xue-ac2/online-retail-rfm-gmm).
Model SHA-256 hashes identify exactly which artifacts were used. The GMM supplies membership
probabilities, conditional on its fitted parameters. To predict a subsequent paid event, each
component’s 28-day repeat rate was estimated from four historical UCI snapshots, weighting
each source customer by its membership probability and applying Jeffreys smoothing. Each
external forecast is the sum of its component membership probabilities multiplied by those
source repeat rates. Katcher’s features and outcomes were used for scoring and evaluation.
The frequency and recency-plus-frequency logistic baselines use the same source windows and
labels within each cohort. The intercept-only comparator uses UCI prevalence.

## External evaluation

Feature window: 2023-04-19 up to 2023-06-18, exclusive.
Outcome window: 2023-06-18 up to 2023-07-16, exclusive.
Dates follow Seoul local time. Positive line quantity and unit price, a valid paid timestamp,
and populated user, order and product identifiers qualify a row. Exact duplicates are checked
before aggregation. Since the status-code mapping is undocumented in the source, the outcome
is a recorded positive paid event. Payment reversal and completed-fulfillment outcomes are
outside the label definition. Daily ECB reference rates convert nominal KRW amounts to GBP
at the latest rate available by the prior Seoul date. There is no inflation or
purchasing-power adjustment.

| representation | predictor | target_n | auc | ap | brier | log_loss | mean_risk | observed_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfm4_all | UCI prevalence | 35960 | 0.500 | 0.208 | 0.192 | 0.575 | 0.373 | 0.208 |
| rfm4_all | UCI frequency-only logistic | 35960 | 0.742 | 0.475 | 0.168 | 0.524 | 0.390 | 0.208 |
| rfm4_all | UCI recency + frequency logistic | 35960 | 0.711 | 0.497 | 0.170 | 0.531 | 0.391 | 0.208 |
| rfm4_all | Frozen Python GMM + UCI risks | 35960 | 0.729 | 0.375 | 0.170 | 0.521 | 0.371 | 0.208 |
| rfm4_all | Frozen MATLAB GMM + UCI risks | 35960 | 0.729 | 0.375 | 0.170 | 0.521 | 0.371 | 0.208 |
| rfm4_eligible | UCI prevalence | 5806 | 0.500 | 0.568 | 0.307 | 0.846 | 0.815 | 0.568 |
| rfm4_eligible | UCI frequency-only logistic | 5806 | 0.657 | 0.705 | 0.303 | 0.858 | 0.838 | 0.568 |
| rfm4_eligible | UCI recency + frequency logistic | 5806 | 0.638 | 0.713 | 0.307 | 0.872 | 0.841 | 0.568 |
| rfm4_eligible | Frozen Python GMM + UCI risks | 5806 | 0.615 | 0.651 | 0.296 | 0.843 | 0.814 | 0.568 |
| rfm4_eligible | Frozen MATLAB GMM + UCI risks | 5806 | 0.610 | 0.649 | 0.296 | 0.843 | 0.814 | 0.568 |
| rfm5_eligible | UCI prevalence | 5806 | 0.500 | 0.568 | 0.307 | 0.846 | 0.815 | 0.568 |
| rfm5_eligible | UCI frequency-only logistic | 5806 | 0.657 | 0.705 | 0.303 | 0.858 | 0.838 | 0.568 |
| rfm5_eligible | UCI recency + frequency logistic | 5806 | 0.638 | 0.713 | 0.307 | 0.872 | 0.841 | 0.568 |
| rfm5_eligible | Frozen Python GMM + UCI risks | 5806 | 0.599 | 0.689 | 0.300 | 0.828 | 0.814 | 0.568 |
| rfm5_eligible | Frozen MATLAB GMM + UCI risks | 5806 | 0.599 | 0.689 | 0.300 | 0.828 | 0.814 | 0.568 |

Average precision is interpreted against the observed outcome prevalence. Lower Brier and log
loss indicate better probabilistic forecasts. Confidence intervals resample target customers
with replacement, using the same draw for both predictors. They quantify variation conditional
on the frozen models, source calibration and this one external observation window.

## Transfer of the unsupervised assignments

With the same GMM and 60-day feature construction applied to both retailers,
**79.6%** of the all-customer
Katcher’s profiles fall below the UCI source fifth-percentile log density. Among these,
**100.0%** still have
maximum component membership at least 0.90. This diagnostic compares densities under
fixed preprocessing and parameters. It does not use external customer labels.

The all-customer MATLAB model’s hard grouping has ARI
**1.000**
against the one-order indicator on Katcher’s.
The hard-group risk gives AUC 0.711, the same as the
one-versus-multiple order rule. Rounding the soft risks to six decimals gives AUC
0.728. The all-customer soft ranking gain over the binary
split therefore survives this numerical-resolution check.

| representation | backend | target_n | source_p05_log_density | target_median_log_density | target_share_below_source_p05 | target_median_max_p | high_confidence_outside_support_share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rfm4_all | python | 35960 | -7.221 | -10.015 | 0.796 | 1.000 | 1.000 |
| rfm4_all | matlab | 35960 | -7.221 | -10.015 | 0.796 | 1.000 | 1.000 |
| rfm4_eligible | python | 5806 | -8.061 | -17.790 | 0.856 | 1.000 | 0.938 |
| rfm4_eligible | matlab | 5806 | -8.061 | -17.790 | 0.856 | 1.000 | 0.938 |
| rfm5_eligible | python | 5806 | -14.335 | -23.125 | 0.974 | 0.985 | 0.718 |
| rfm5_eligible | matlab | 5806 | -14.335 | -23.125 | 0.974 | 0.985 | 0.717 |

## Interpretation limits

One later retailer and time window test transfer to this sample. Differences in assortment,
customer acquisition, observation coverage and purchasing power can contribute to density
shift and calibration error. The fixed model was originally fit on the longer UCI study
window. Its source risk calibration and density reference here use the same short landmark
definition as the external test, with repeated source customers pooled across landmarks.
The design measures association with later recorded purchases. There is no randomized
intervention or independently observed true segment label.

[Audit](target_audit.json) · [Status-code totals](target_status_audit.csv) ·
[Frozen artifact hashes](frozen_model_manifest.json) · [All forecast metrics](prediction_metrics.csv) ·
[Paired comparisons](paired_bootstrap.csv) · [Numerical-resolution check](ranking_resolution.csv) ·
[Shortlist hit rates](top_share_results.csv) · [Observed repeat rates by order count](frequency_observations.csv) ·
[ROC and calibration](external_repurchasing.png) ·
[Katcher’s source](https://www.mdpi.com/2076-3417/14/16/7255) ·
[ECB exchange rate source](https://data.ecb.europa.eu/help/api/data)
