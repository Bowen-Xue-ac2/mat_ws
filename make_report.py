"""Build the study reports from the saved audit, model, and profile outputs."""
import json

import numpy as np
import pandas as pd

from data_pipeline import FOUR, ISD, RESULTS, TABLES, output


def read(name, **options):
    return pd.read_csv(TABLES / f"{name}.csv", **options)


def meta(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def md(frame, digits=3):
    headings = list(frame.columns)

    def display(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:,.{digits}f}"
        if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
            return f"{x:,}"
        return str(x).replace("|", r"\|")

    def line(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)),
                      *(line([display(x) for x in row]) for row in frame.itertuples(index=False, name=None))])


def save(name, text):
    (RESULTS / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8")


def cleaning(customers):
    source = meta("source_manifest")
    flags = read("cleaning_flags").set_index("flag")
    flow = read("cleaning_flow")
    refunds = read("return_matching").iloc[0]
    duplicates = read("duplicate_treatment").set_index("treatment")
    extremes = read("transaction_extreme_values").iloc[0]
    retained = int(flow.loc[flow.disposition.eq("retained_identified_purchase"), "rows"].iloc[0])
    retained_eda = int(flags.loc["validated_goods_purchase", "rows"])
    missing = int(flags.loc["missing_or_invalid_customer_id", "rows"])
    exact = int(flags.loc["exact_duplicate_repeat", "rows"])
    assert flow.rows.sum() == source["rows"]
    gross_extra = duplicates.loc["retain_exact_repeats", "gross_gbp"] - duplicates.loc[
        "exclude_exact_repeats", "gross_gbp"]
    report = f"""
# Transaction cleaning report

## Scope and reconciliation

The original workbook has {source['rows']:,} observed rows and eight columns. All {source['rows']:,}
rows reconcile into the exclusive dispositions below. Their precedence is applied in source order
by the cleaning script. Raw audit flags are overlapping and use the original workbook as their
denominator. [Source provenance](../SOURCE.md) · [Schema](tables/source_schema.csv)

**Customer feature input** contains {retained:,} valid, identified purchase lines from
{len(customers):,} customers. **Transaction purchase EDA** includes {retained_eda:,} valid purchase
lines, retaining anonymous purchases where the customer ID is irrelevant. Of the {missing:,} raw
rows without a usable customer ID, {retained_eda-retained:,} still satisfy the purchase criteria.
Rows excluded from the customer purchase table can contribute cancellation and return measures.

{md(flow.rename(columns={'disposition':'Disposition','rows':'Rows','pct_raw':'Percent of raw'}))}

## Rules and audit

- Exact duplicates match all eight parsed source fields before case or whitespace normalization.
  The primary analysis retains the first row in each exact match group and drops {exact:,} repeats.
  The workbook has no line-level key to distinguish true ledger repeats from identical separate
  sale lines. Keeping exact repeats changes identified gross spending by GBP {gross_extra:,.2f}
  and leaves the customer count unchanged. Other rows sharing InvoiceNo and StockCode remain eligible.
- Purchase lines require a six-digit invoice, a valid timestamp, a positive integral quantity, a
  positive unit price and a merchandise code. Standard numbered SKU formats and the observed
  `DCGS…` merchandise and `PADS` code are included. Codes outside this rule are listed for
  inspection. The rule can miss undocumented legitimate SKUs. Missing descriptions alone do not
  exclude a qualifying line.
- Cancellation indicators come from InvoiceNo beginning with C. Valid goods returns require
  negative units and positive price, a supported invoice identifier and merchandise SKU. Other
  negatives include adjustments or records whose cause cannot be established from the source.
  Zero-price lines and credit/charge codes are outside the positive-price merchandise definition.
- Refund matching uses FIFO allocation to a strictly earlier in-window purchase with the same
  known customer, SKU and six-decimal price key. Identified return lines total
  {int(refunds.identified_return_lines):,}, with {int(refunds.matched_any_lines):,} partially or
  fully matched. Of GBP {refunds.observed_gbp:,.2f} observed return value,
  GBP {refunds.matched_gbp:,.2f} could be allocated and GBP {refunds.unmatched_gbp:,.2f} was left
  unmatched. The source lacks an original-invoice reference. Adjusted monetary value is partial.
- {int(extremes.lines_above_threshold):,} valid purchase lines exceed the gross p99.9 threshold of
  GBP {extremes.p99_9_gross_gbp:,.2f}. The maximum is GBP {extremes.maximum_gross_gbp:,.2f}.
  No transaction or customer is excluded from the primary analysis based on value alone.

[Overlapping audit counts and percentages](tables/cleaning_flags.csv) ·
[Exclusive dispositions](tables/cleaning_flow.csv) · [Stock code audit](tables/excluded_stock_codes.csv) ·
[Duplicate sensitivity](tables/duplicate_treatment.csv) · [Refund allocation](tables/return_matching.csv) ·
[Return customer coverage](tables/return_customer_coverage.csv) · [Extreme values](tables/transaction_extreme_values.csv)
"""
    save("cleaning_report", report)


def eda(customers):
    month = read("transactions_monthly")
    country = read("transactions_country")
    baskets = read("basket_distribution", index_col=0)
    dist = read("customer_distribution", index_col=0)
    concentration = read("customer_spend_concentration")
    peak = month.loc[~month.partial_month].sort_values("purchase_lines", ascending=False).iloc[0]
    uk = country.loc[country.Country.eq("United Kingdom")].iloc[0]
    cross = read("feature_correlation_spearman", index_col=0)
    feature_cols = FOUR + [ISD]
    skew = pd.DataFrame({"feature": feature_cols,
                         "raw_skew": customers[feature_cols].skew().to_numpy(),
                         "log1p_skew": np.log1p(customers[feature_cols]).skew().to_numpy()})
    output(skew, "feature_transformation_skewness")
    missing = read("feature_availability")
    report = f"""
# Exploratory data analysis

## Transaction and basket distributions

Transaction rows, complete invoices and customers are distinct units. Monthly totals show
{peak.month} had the most valid purchase lines among complete months ({peak.purchase_lines:,.0f}).
December 2011 contains only the first nine days. The single observed annual cycle limits
claims about recurrent seasonality. UK transactions account for
{uk.purchase_lines / country.purchase_lines.sum():.1%} of valid purchase lines. The reported
country mix is customer registration geography as recorded by UCI.

The median valid basket has {baskets.loc['lines','50%']:.0f} lines,
{baskets.loc['distinct_skus','50%']:.0f} distinct SKUs and gross value
GBP {baskets.loc['gross_gbp','50%']:,.2f}. Return counts and refund values are tracked by
month and country, separate from purchase volume. Extreme quantity and price values, and
the heavy right tail of basket value, are visible in the linked quantiles and plots.

[Monthly transactions and active buyers](tables/transactions_monthly.csv) ·
[Country](tables/transactions_country.csv) · [SKU](tables/transactions_sku.csv) ·
[Returns by country](tables/returns_country.csv) · [Observed transactions](tables/transaction_distribution.csv) ·
[Purchase lines](tables/purchase_line_distribution.csv) · [Basket statistics](tables/basket_distribution.csv) ·
[Transaction figure](figures/11_transaction_eda.png)

## Customer behavior

The median customer made {dist.loc['frequency_invoices','50%']:.0f} purchases, last purchased
{dist.loc['recency_days','50%']:.0f} days before the snapshot, spent
GBP {dist.loc['gross_gbp','50%']:,.2f} gross, and purchased
{dist.loc['sku_breadth','50%']:.0f} distinct SKUs. The highest-spend 1% contribute
{concentration.iloc[0].gross_share:.1%} of the identified gross value. The pairwise Spearman
association of invoice count with gross spend is {cross.loc['frequency_invoices','gross_gbp']:.2f}.
These variables contain overlapping purchasing signals. Observed-day purchase gaps and the
dispersion of those gaps have different denominators.

{md(dist.loc[feature_cols, ['count','mean','std','50%','95%','99%','skewness','excess_kurtosis']].rename_axis("Feature").reset_index())}

## Transformation and availability

The table reports skewness in the two modeled domains. Standard and robust scaling are affine
within each feature and preserve marginal skewness. Logging changes the domain and reduces
some heavy right tails. Correlation tables use available pairs, with pair counts reported
because ISD is structurally absent for short histories.

{md(skew)}

{md(missing)}

[Customer distributions](tables/customer_distribution.csv) · [Purchase-day gaps](tables/purchase_gap_distribution.csv) ·
[Monthly active-customer spending and frequency](tables/customers_monthly.csv) ·
[Spending concentration](tables/customer_spend_concentration.csv) · [Eligibility comparison](tables/interval_eligibility.csv) ·
[Feature dictionary](../FEATURES.md) · [Feature distributions](figures/01_feature_distributions.png) ·
[Correlations](figures/02_feature_correlations.png)
"""
    save("eda_report", report)


def modeling(summary):
    grid = read("gmm_grid")
    limits = read("gmm_search_bounds")
    chosen = read("gmm_selected_specifications")
    main = chosen.loc[chosen.preprocess.eq("log1p_standard")]
    chosen_cols = ["representation", "covariance", "k", "aic", "bic", "holdout_loglik",
                   "silhouette", "davies_bouldin", "calinski_harabasz"]
    capped = int((limits.k_upper.eq(20) & limits.edge_improving).sum())
    baselines = read("kmeans_baseline")
    best_kmeans = baselines.sort_values("silhouette", ascending=False).drop_duplicates("representation")
    kmeans_cols = ["representation", "k", "silhouette", "davies_bouldin", "calinski_harabasz"]
    stable = read("gmm_stability")
    stability = stable.groupby(["representation", "method"]).agg(
        converged=("converged", "sum"), median_ari=("hard_ari", "median"),
        minimum_ari=("hard_ari", "min"), median_posterior_delta=("mean_absolute_posterior_delta", "median")
    ).reset_index()
    temporal = read("temporal_validation")
    outliers = read("preprocessing_and_outlier_sensitivity")
    ablation = read("feature_ablation")
    isd_ari = ablation.loc[ablation.representation.eq("rfm5_eligible") &
                           ablation.dropped_feature.eq(ISD), "hard_ari"].iloc[0]
    report = f"""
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

The analysis fit {len(grid):,} cross-sectional candidates, with {int(grid.converged.sum()):,}
converged. K starts at 1–8 and expands to 12, 16 or 20 when AIC/BIC minimizes at the edge,
or either curve is still decreasing at the final step. At K=20, {capped} representation,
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

{md(main[chosen_cols])}

The four-feature eligible result selects K={summary['rfm4_eligible']['k']} with a negative
held-out silhouette. It is a density-oriented comparison with weak hard-group separation.
The five-feature and four-feature eligible fits have adjusted Rand index
{summary['same_cohort_4_vs_5_ari']:.3f}. This combines the ISD change and different selected
K/covariance. Holding the five-feature fit's K and covariance fixed, dropping ISD yields
ARI {isd_ari:.3f}. Feature ablation is a specification sensitivity diagnostic.

## K-Means baseline

The strongest K-Means silhouette per representation is shown on the same transformed
holdout. The full baseline table also contains matched-K comparisons. Its fit criterion
is inertia, so GMM likelihood and information criteria do not apply.

{md(best_kmeans[kmeans_cols])}

## Stability and temporal check

Initialization runs use 12 single-start fits. Bootstrap runs use 30 customer resamples
and four starts at fixed selected K, covariance and preprocessing. Predictions are aligned
by a maximum posterior-overlap permutation on the original cohort. Bootstrap intervals
describe refit variability of means and weights, conditional on preprocessing and the selected
specification. They are separate from per-customer assignment entropy.

{md(stability)}

The earlier 150-day window ends just before 2011-07-01. The later 150-day window ends
just before 2011-12-10. Their transaction windows are disjoint. Earlier snapshots alone
select K/covariance and fit preprocessing and GMM parameters. The later window is scored
with that frozen fit. Changes among repeat-observed customers can reflect changing
behavior or different observed coverage. This is a descriptive stability check across
one retailer's two time windows.

{md(temporal[['representation','k','covariance','train_n','later_n','shared_customers',
             'early_loglik','later_loglik','later_silhouette','shared_customer_label_change']])}

## Scaling and extreme-value sensitivity

Results compare raw or log1p inputs with StandardScaler and RobustScaler. The top-1%
sensitivity removes high-gross customers from fitting only and scores the original cohort
with the refitted model. The headline results include those customers.

{md(outliers[['representation','treatment','k','hard_ari','mean_absolute_posterior_delta']])}

[Grid](tables/gmm_grid.csv) · [AIC/BIC boundary trace](tables/gmm_search_bounds.csv) ·
[Selected specs](tables/gmm_selected_specifications.csv) · [K-Means](tables/kmeans_baseline.csv) ·
[Stability](tables/gmm_stability.csv) · [Temporal grid](tables/temporal_gmm_grid.csv) ·
[Temporal bounds](tables/temporal_search_bounds.csv) · [Temporal scores](tables/temporal_validation.csv) ·
[Feature ablation](tables/feature_ablation.csv) · [Model selection curves](figures/03_model_selection.png)
"""
    save("model_selection_report", report)


def synthesis(customers, summary):
    all_ = summary["rfm4_all"]
    five = summary["rfm5_eligible"]
    join = customers.join(read("rfm4_all_assignments", index_col="CustomerID")[["segment"]])
    crosstab = pd.crosstab(join.segment, join.frequency_invoices.eq(1))
    atlas = read("rfm5_eligible_profiles")
    profile = atlas.loc[atlas.method.eq("hard") & atlas.feature.isin(FOUR + [ISD])].pivot(
        index="segment", columns="feature", values="median").reset_index()
    profile = read("rfm5_eligible_segment_sizes")[["segment", "hard_customers", "hard_share",
                                                 "weighted_customers"]].merge(profile, on="segment")
    mat = meta("matlab_validation")
    report = f"""
# E-commerce customer profiling with Extended RFM and GMM

## Material Passport

Empirical artifact for UCI Online Retail, DOI `10.24432/C5BW33`. Source identity and byte-level
verification are documented in the [source record](../SOURCE.md). The observed workbook stays
local. Python and MATLAB numerical checks were executed with the versions and seed in the
[run metadata](model_run_metadata.json) and [MATLAB verification](matlab_validation.json).

## Findings

The transaction workbook covers one UK-based online retailer from December 2010 to December
2011. Cleaning produced {len(customers):,} identified purchasing customers. The main
four-feature GMM uses {all_['k']} full-covariance components. Its hard split exactly matches
the split between {int(crosstab[True].sum()):,} single-invoice and
{int(crosstab[False].sum()):,} multi-invoice customers. The high posterior concentration is
consistent with the discrete frequency spike. It does not establish two underlying customer
types. Dropping invoice frequency materially changes these assignments.

ISD is observable for {five['customers']:,} customers ({five['customers']/len(customers):.1%}).
Eligibility disproportionately retains repeat purchasers, so the study compares both four
and five features on the same eligible cohort, in addition to four features on all purchasers.
Campaign percentage is unavailable for the entire dataset. The available extension therefore
contains five features.

The five-feature tied-covariance fit yields {five['k']} components. The largest contains
{int(profile.hard_customers.max()):,} hard assignments ({profile.hard_share.max():.1%}).
{five['ambiguous_max_share']:.1%} of its customers have maximum posterior below 0.70, and
{five['ambiguous_gap_share']:.1%} have a top-two gap below 0.20. These are descriptive
thresholds. `H_i = -sum_k(r_ik log(r_ik))` summarizes membership dispersion conditional on
the fitted model, with zero-probability terms contributing zero.

## Five-feature profile medians

{md(profile[['segment','hard_customers','hard_share','weighted_customers']+FOUR+[ISD]], 2)}

The larger segment covers many moderate-frequency customers. Smaller components distinguish
patterns such as very high gross spend and invoice frequency, or a low SKU count despite
multiple invoices. These are summaries of recorded behaviors. The full tables report
hard and posterior-weighted means, medians, quantiles, standard deviations, standardized
deviations, and observed mass for each feature. A weighted headcount sums posterior
probabilities. A weighted median uses the posterior-weighted empirical distribution.

The MATLAB scorer matched the Python model on all {mat['customers']:,} primary rows,
with maximum absolute probability difference {mat['maximum_posterior_delta']:.2e} and
{mat['label_mismatches']} hard-label mismatches. A MATLAB EM refit from those parameters converged.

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
[Model selection](model_selection_report.md) · [All-customer assignments](tables/rfm4_all_assignments.csv) ·
[All-customer probabilities](tables/rfm4_all_membership.csv) · [Five-feature assignments](tables/rfm5_eligible_assignments.csv) ·
[Five-feature probabilities](tables/rfm5_eligible_membership.csv) · [Five-feature profiles](tables/rfm5_eligible_profiles.csv) ·
[Probability-weighted heatmap](figures/06_cluster_profile_heatmap.png) ·
[Assignment confidence](figures/08_membership_confidence.png) · [Entropy](figures/09_membership_entropy.png)
"""
    save("research_report", report)


if __name__ == "__main__":
    feature_data = read("customer_features", index_col="CustomerID")
    summary = meta("research_summary")
    cleaning(feature_data)
    eda(feature_data)
    modeling(summary)
    synthesis(feature_data, summary)
    print("Wrote four Markdown research reports", flush=True)
