# GMM model selection and validation

The model evaluates `p(x_i) = sum_k pi_k N(x_i | mu_k, Sigma_k)` for each customer. In the
EM E-step, `r_ik = pi_k N(x_i | mu_k, Sigma_k) / p(x_i)`. The M-step updates the component
weights, means and covariances using the responsibilities as weights. AIC and BIC use the
summed training log likelihood and the free-parameter count of each covariance structure.
Four covariance structures were compared. The grid
uses seed 352, four K-means starts, regularization `1e-5`, and a fixed 75/25 customer split for
each representation. Matched-cohort representations share customer order and split.
Scalers are fit on the corresponding training partition. Final descriptive profiles refit
with 16 starts on their full respective cohorts.

## Grid and selection

The analysis fit 844 cross-sectional candidates, with 844
converged. K starts at 1–8 and expands to 12, 16 or 20 when AIC/BIC minimizes at the edge,
or either curve is still decreasing at the final step. At K=20, 21 representation,
preprocessing and covariance combinations still met the expansion criterion. This bounds
the search and leaves higher-K behavior unresolved.

Within each representation and preprocessing combination, candidates must converge, use all
K components on the holdout, and put at least five customers or 1% of the holdout in each
hard group, whichever is larger. Weighted metric ranks combine training BIC (25%), AIC (10%),
held-out mean log likelihood (25%), silhouette (20%), Davies–Bouldin (10%) and
Calinski–Harabasz (10%). These are the winning descriptive fits for the main log1p and
standard scaling specification. The holdout is used in candidate selection, so these
metrics are tuning diagnostics. Values of likelihood and information criteria are only
compared within a common representation, cohort and transformation.

| representation | covariance | k | aic | bic | holdout_loglik | silhouette | davies_bouldin | calinski_harabasz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfm4_all | full | 2 | 19,462.832 | 19,639.338 | -2.906 | 0.279 | 1.126 | 562.853 |
| rfm4_eligible | diag | 15 | 5,516.966 | 6,222.534 | -2.081 | -0.057 | 3.975 | 46.580 |
| rfm5_eligible | tied | 5 | 17,287.369 | 17,519.048 | -6.178 | 0.189 | 1.346 | 97.324 |

The four-feature eligible result selects K=15 with a negative
held-out silhouette. It is a density-oriented comparison with weak hard-group separation.
The five-feature and four-feature eligible fits have adjusted Rand index
0.074. This combines the ISD change and different selected
K/covariance. Holding the five-feature fit's K and covariance fixed, dropping ISD yields
ARI 0.515. Feature ablation is a specification sensitivity diagnostic.

## K-Means baseline

The strongest K-Means silhouette per representation is shown on the same transformed
holdout. The full baseline table also contains matched-K comparisons. Its fit criterion
is inertia, so GMM likelihood and information criteria do not apply.

| representation | k | silhouette | davies_bouldin | calinski_harabasz |
| --- | --- | --- | --- | --- |
| rfm4_all | 2 | 0.408 | 0.933 | 1,017.755 |
| rfm4_eligible | 2 | 0.347 | 1.091 | 311.795 |
| rfm5_eligible | 2 | 0.303 | 1.229 | 239.238 |

## Stability and temporal check

Initialization runs use 12 single-start fits. Bootstrap runs use 30 customer resamples
and four starts at fixed selected K, covariance and preprocessing. Predictions are aligned
by a maximum posterior-overlap permutation on the original cohort. Bootstrap intervals
describe refit variability of means and weights, conditional on preprocessing and the selected
specification. They are separate from per-customer assignment entropy.

| representation | method | converged | median_ari | minimum_ari | median_posterior_delta |
| --- | --- | --- | --- | --- | --- |
| rfm4_all | bootstrap | 30 | 1.000 | 0.162 | 0.000 |
| rfm4_all | initialization | 12 | 1.000 | 1.000 | 0.000 |
| rfm4_eligible | bootstrap | 30 | 0.811 | 0.775 | 0.031 |
| rfm4_eligible | initialization | 12 | 0.814 | 0.743 | 0.030 |
| rfm5_eligible | bootstrap | 30 | 0.898 | 0.278 | 0.017 |
| rfm5_eligible | initialization | 12 | 0.732 | 0.358 | 0.058 |

The earlier 150-day window ends just before 2011-07-01. The later 150-day window ends
just before 2011-12-10. Their transaction windows are disjoint. Earlier snapshots alone
select K/covariance and fit preprocessing and GMM parameters. The later window is scored
with that frozen fit. Changes among repeat-observed customers can reflect changing
behavior or different observed coverage. This is a descriptive stability check across
one retailer's two time windows.

| representation | k | covariance | train_n | later_n | shared_customers | early_loglik | later_loglik | later_silhouette | shared_customer_label_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfm4_all | 2 | full | 2,548 | 3,288 | 1,750 | -2.337 | -2.766 | 0.284 | 0.323 |
| rfm4_eligible | 5 | full | 637 | 1,015 | 432 | -1.976 | -2.164 | 0.051 | 0.556 |
| rfm5_eligible | 5 | full | 637 | 1,015 | 432 | -3.210 | -3.515 | 0.030 | 0.558 |

## Scaling and extreme-value sensitivity

Results compare raw or log1p inputs with StandardScaler and RobustScaler. The top-1%
sensitivity removes high-gross customers from fitting only and scores the original cohort
with the refitted model. The headline results include those customers.

| representation | treatment | k | hard_ari | mean_absolute_posterior_delta |
| --- | --- | --- | --- | --- |
| rfm4_all | log1p_robust | 2 | 1.000 | 0.000 |
| rfm4_all | raw_standard | 5 | 0.417 | — |
| rfm4_all | raw_robust | 6 | 0.141 | — |
| rfm4_all | exclude_top_1pct_gross_from_fit | 2 | 1.000 | 0.000 |
| rfm4_eligible | log1p_robust | 10 | 0.811 | — |
| rfm4_eligible | raw_standard | 6 | 0.185 | — |
| rfm4_eligible | raw_robust | 3 | 0.129 | — |
| rfm4_eligible | exclude_top_1pct_gross_from_fit | 15 | 0.819 | 0.032 |
| rfm5_eligible | log1p_robust | 4 | 0.175 | — |
| rfm5_eligible | raw_standard | 4 | 0.209 | — |
| rfm5_eligible | raw_robust | 3 | 0.241 | — |
| rfm5_eligible | exclude_top_1pct_gross_from_fit | 5 | 0.776 | 0.041 |

[Grid](tables/gmm_grid.csv) · [AIC/BIC boundary trace](tables/gmm_search_bounds.csv) ·
[Selected specs](tables/gmm_selected_specifications.csv) · [K-Means](tables/kmeans_baseline.csv) ·
[Stability](tables/gmm_stability.csv) · [Temporal grid](tables/temporal_gmm_grid.csv) ·
[Temporal bounds](tables/temporal_search_bounds.csv) · [Temporal scores](tables/temporal_validation.csv) ·
[Feature ablation](tables/feature_ablation.csv) · [Model selection curves](figures/03_model_selection.png)
