# MATLAB model version

This version fits the mixtures from their own MATLAB initializations. The MATLAB Engine
calls the project's MATLAB EM implementation for the candidate grid, final fits, bootstrap
refits, temporal study and posterior evaluation. The two versions share the customer
snapshots, Python preprocessing, split rules, rank criteria, separation metrics, K-Means
baseline and reporting code. MATLAB seeds use MATLAB's RNG and K-means initialization.

## Selected results

The cross-sectional search evaluated 856 candidates. 856
converged. 23 configurations still
met the expansion rule at the preset K=20 cap.

| representation | covariance | k | aic | bic | holdout_loglik | silhouette | davies_bouldin | calinski_harabasz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rfm4_all | full | 2 | 19,462.832 | 19,639.338 | -2.906 | 0.279 | 1.126 | 562.853 |
| rfm4_eligible | diag | 15 | 5,516.966 | 6,222.534 | -2.081 | -0.057 | 3.975 | 46.580 |
| rfm5_eligible | tied | 5 | 17,287.369 | 17,519.048 | -6.178 | 0.189 | 1.346 | 97.324 |

| representation | customers | ambiguous_share_max_p_below_070 | median_entropy_nats |
| --- | --- | --- | --- |
| rfm4_all | 4,334 | 0.000 | -0.000 |
| rfm4_eligible | 1,907 | 0.105 | 0.029 |
| rfm5_eligible | 1,907 | 0.106 | 0.100 |

## Matched comparison with the Python version

Rows use identical customers within each representation. Adjusted Rand index compares
partitions independently of label order. Posterior differences are reported only when K
is equal, after a permutation that maximizes posterior overlap.

| representation | customers | python_k | matlab_k | hard_ari | aligned_label_agreement | mean_absolute_posterior_delta | p95_row_max_posterior_delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rfm4_all | 4,334 | 2 | 2 | 1.000 | 1.000 | 0.000 | 0.000 |
| rfm4_eligible | 1,907 | 15 | 15 | 1.000 | 1.000 | 0.000 | 0.000 |
| rfm5_eligible | 1,907 | 5 | 5 | 1.000 | 1.000 | 0.000 | 0.001 |

Different initializations and solver behavior can lead EM to different solutions. Agreement
between backends describes robustness under the studied specifications. Disagreement is
interpreted together with convergence, component sizes, and assignment uncertainty.

## Refit and temporal stability

| representation | method | converged | median_ari | minimum_ari | median_posterior_delta |
| --- | --- | --- | --- | --- | --- |
| rfm4_all | bootstrap | 30 | 1.000 | 0.166 | 0.000 |
| rfm4_all | initialization | 12 | 1.000 | 1.000 | 0.000 |
| rfm4_eligible | bootstrap | 30 | 0.809 | 0.775 | 0.031 |
| rfm4_eligible | initialization | 12 | 0.822 | 0.743 | 0.029 |
| rfm5_eligible | bootstrap | 30 | 0.898 | 0.278 | 0.017 |
| rfm5_eligible | initialization | 12 | 0.728 | 0.367 | 0.059 |

| representation | k | covariance | train_n | later_n | later_loglik | later_silhouette | shared_customer_label_change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rfm4_all | 2 | full | 2,548 | 3,288 | -2.766 | 0.284 | 0.323 |
| rfm4_eligible | 5 | full | 637 | 1,015 | -2.164 | 0.051 | 0.556 |
| rfm5_eligible | 5 | full | 637 | 1,015 | -3.515 | 0.030 | 0.558 |

## Outputs

[Full candidate grid](tables/gmm_grid.csv) · [Selected specifications](tables/gmm_selected_specifications.csv) ·
[Backend comparison](tables/backend_comparison.csv) · [Outlier and transform sensitivity](tables/preprocessing_and_outlier_sensitivity.csv) ·
[Feature ablation](tables/feature_ablation.csv) · [Temporal results](tables/temporal_validation.csv) ·
[Four-feature profiles](tables/rfm4_all_profiles.csv) · [Five-feature profiles](tables/rfm5_eligible_profiles.csv) ·
[Profile heatmap](figures/06_cluster_profile_heatmap.png) · [Model selection curves](figures/03_model_selection.png) ·
[PCA visualization](figures/05_pca_segments.png)
