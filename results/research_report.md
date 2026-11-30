# E-commerce customer profiling with Extended RFM and GMM

## Material Passport

Empirical artifact for UCI Online Retail, DOI `10.24432/C5BW33`. Source identity and byte-level
verification are documented in the [source record](../SOURCE.md). The source workbook and customer-level tables can be reproduced locally. Python and MATLAB numerical checks were executed with the versions and seed in the
[run metadata](model_run_metadata.json) and [MATLAB verification](matlab_validation.json).

## Findings

The transaction workbook covers one UK-based online retailer from December 2010 to December
2011. Cleaning produced 4,334 identified purchasing customers. The main
four-feature GMM uses 2 full-covariance components. Its hard split exactly matches
the split between 1,505 single-invoice and
2,829 multi-invoice customers. The high posterior concentration is
consistent with the discrete frequency spike. It does not establish two underlying customer
types. Dropping invoice frequency materially changes these assignments.

ISD is observable for 1,907 customers (44.0%).
Eligibility disproportionately retains repeat purchasers, so the study compares both four
and five features on the same eligible cohort, in addition to four features on all purchasers.
Campaign percentage is unavailable for the entire dataset. The available extension therefore
contains five features.

The five-feature tied-covariance fit yields 5 components. The largest contains
1,315 hard assignments (69.0%).
10.6% of its customers have maximum posterior below 0.70, and
4.9% have a top-two gap below 0.20. These are descriptive
thresholds. `H_i = -sum_k(r_ik log(r_ik))` summarizes membership dispersion conditional on
the fitted model, with zero-probability terms contributing zero.

## Five-feature profile medians

| segment | hard_customers | hard_share | weighted_customers | recency_days | frequency_invoices | gross_gbp | sku_breadth | interval_sd_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 300 | 0.16 | 313.33 | 9.00 | 14.00 | 4,836.18 | 131.00 | 16.43 |
| 2 | 1,315 | 0.69 | 1,280.23 | 30.00 | 5.00 | 1,431.78 | 71.00 | 38.18 |
| 3 | 77 | 0.04 | 84.85 | 31.00 | 5.00 | 1,771.20 | 6.00 | 33.72 |
| 4 | 47 | 0.02 | 49.15 | 4.00 | 37.00 | 31,650.78 | 95.00 | 9.28 |
| 5 | 168 | 0.09 | 179.43 | 18.00 | 3.00 | 1,064.93 | 56.00 | 6.36 |

The larger segment covers many moderate-frequency customers. Smaller components distinguish
patterns such as very high gross spend and invoice frequency, or a low SKU count despite
multiple invoices. These are summaries of recorded behaviors. The full tables report
hard and posterior-weighted means, medians, quantiles, standard deviations, standardized
deviations, and observed mass for each feature. A weighted headcount sums posterior
probabilities. A weighted median uses the posterior-weighted empirical distribution.

The MATLAB scorer matched the Python model on all 4,334 primary rows,
with maximum absolute probability difference 2.44e-15 and
0 hard-label mismatches. A MATLAB EM refit from those parameters converged.

## Methods in relation to the literature

- **Ozcan (2026)** extends RFM with depth, campaign spending share, and interval SD in a
  real e-commerce application. This study preserves the definitions where supported, uses
  SKU breadth as a documented proxy, and compares GMM covariance structures and probability
  outputs on UCI transactions. [Extended RFM](https://doi.org/10.3390/jtaer21050142)
- **Alves Gomes, Meisen and Meisen (2025)** study learned customer embeddings. Here we
  retain interpretable transaction aggregates and show the effect of adding one available
  rhythm variable on a common cohort. [Universal customer representations](https://www.mdpi.com/0718-1876/20/1/12)
- **Dew et al. (2026)** discuss probability models for heterogeneity and uncertainty. The
  current model reports posterior membership, while resampling measures a different
  source of variation in the estimated fit. [Probabilistic machine learning](https://doi.org/10.1016/j.ijresmar.2024.11.002)
- **Padilla, Ascarza and Netzer (2025)** fuse clickstream and purchases across journeys
  to model contextual heterogeneity. UCI supports observed purchase intervals and purchases,
  with no paths or browsing events to resolve journey context. [Customer journeys](https://doi.org/10.1007/s11129-024-09287-y)
- **Wang et al. (2026)** use online reviews to study preference heterogeneity. This
  study describes transaction-pattern differences. Product-level sentiment and preferences
  require review or other data. [Preference heterogeneity](https://doi.org/10.1016/j.jbusres.2026.116314)

## Limitations and questions for further research

The cohort excludes anonymous buyers, and the ISD subgroup has a different observed purchase
history. Pre-window purchases, latent demand, category taxonomy, campaign exposure, list price,
and full refund linkages remain unobserved. Calendar-time co-movement and cluster membership
do not identify causal relationships. All statements about profile differences describe these
observations and fitted probabilities.

Invoice counts create discrete spikes under continuous Gaussian densities, and covariance
regularization affects how tightly components can fit those spikes. Several AIC/BIC curves
are still improving at the finite search boundary. Which customer patterns replicate in a
second annual cycle or retailer? Do the small groups remain distinct under an independently
verified merchandise taxonomy or a different observation window? The temporal, scaling and
outlier checks show which conclusions are sensitive to modeling choices.

[Cleaning](cleaning_report.md) · [EDA](eda_report.md) · [Feature definitions](../FEATURES.md) ·
[Model selection](model_selection_report.md) · All-customer assignments (generated locally) ·
All-customer probabilities (generated locally) · Five-feature assignments (generated locally) ·
Five-feature probabilities (generated locally) · [Five-feature profiles](tables/rfm5_eligible_profiles.csv) ·
[Probability-weighted heatmap](figures/06_cluster_profile_heatmap.png) ·
[Assignment confidence](figures/08_membership_confidence.png) · [Entropy](figures/09_membership_entropy.png)
