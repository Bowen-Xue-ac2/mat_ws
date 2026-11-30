# Exploratory data analysis

## Transaction and basket distributions

Transaction rows, complete invoices and customers are distinct units. Monthly totals show
2011-11 had the most valid purchase lines among complete months (81,727).
December 2011 contains only the first nine days. The single observed annual cycle limits
claims about recurrent seasonality. UK transactions account for
91.6% of valid purchase lines. The reported
country mix is customer registration geography as recorded by UCI.

The median valid basket has 15 lines,
15 distinct SKUs and gross value
GBP 302.20. Return counts and refund values are tracked by
month and country, separate from purchase volume. Extreme quantity and price values, and
the heavy right tail of basket value, are visible in the linked quantiles and plots.

[Monthly transactions and active buyers](tables/transactions_monthly.csv) ·
[Country](tables/transactions_country.csv) · [SKU](tables/transactions_sku.csv) ·
[Returns by country](tables/returns_country.csv) · [Observed transactions](tables/transaction_distribution.csv) ·
[Purchase lines](tables/purchase_line_distribution.csv) · [Basket statistics](tables/basket_distribution.csv) ·
[Transaction figure](figures/11_transaction_eda.png)

## Customer behavior

The median customer made 2 purchases, last purchased
51 days before the snapshot, spent
GBP 662.57 gross, and purchased
35 distinct SKUs. The highest-spend 1% contribute
32.2% of the identified gross value. The pairwise Spearman
association of invoice count with gross spend is 0.81.
These variables contain overlapping purchasing signals. Observed-day purchase gaps and the
dispersion of those gaps have different denominators.

| Feature | count | mean | std | 50% | 95% | 99% | skewness | excess_kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recency_days | 4,334 | 93.227 | 100.175 | 51.000 | 312.000 | 369.000 | 1.243 | 0.418 |
| frequency_invoices | 4,334 | 4.246 | 7.635 | 2.000 | 13.000 | 30.000 | 11.949 | 244.166 |
| gross_gbp | 4,334 | 2,015.973 | 8,903.674 | 662.565 | 5,735.216 | 18,715.313 | 19.578 | 489.948 |
| sku_breadth | 4,334 | 61.427 | 85.307 | 35.000 | 204.000 | 353.670 | 6.918 | 99.691 |
| interval_sd_days | 1,907 | 38.808 | 33.799 | 28.711 | 106.773 | 164.671 | 2.043 | 5.709 |

## Transformation and availability

The table reports skewness in the two modeled domains. Standard and robust scaling are affine
within each feature and preserve marginal skewness. Logging changes the domain and reduces
some heavy right tails. Correlation tables use available pairs, with pair counts reported
because ISD is structurally absent for short histories.

| feature | raw_skew | log1p_skew |
| --- | --- | --- |
| recency_days | 1.243 | -0.326 |
| frequency_invoices | 11.949 | 1.214 |
| gross_gbp | 19.578 | 0.399 |
| sku_breadth | 6.918 | -0.244 |
| interval_sd_days | 2.043 | -0.459 |

| feature | available | unavailable | pct_unavailable |
| --- | --- | --- | --- |
| recency_days | 4,334 | 0 | 0.000 |
| frequency_invoices | 4,334 | 0 | 0.000 |
| gross_gbp | 4,334 | 0 | 0.000 |
| sku_breadth | 4,334 | 0 | 0.000 |
| campaign_percentage | 0 | 4,334 | 100.000 |
| interval_sd_days | 1,907 | 2,427 | 55.999 |

[Customer distributions](tables/customer_distribution.csv) · [Purchase-day gaps](tables/purchase_gap_distribution.csv) ·
[Monthly active-customer spending and frequency](tables/customers_monthly.csv) ·
[Spending concentration](tables/customer_spend_concentration.csv) · [Eligibility comparison](tables/interval_eligibility.csv) ·
[Feature dictionary](../FEATURES.md) · [Feature distributions](figures/01_feature_distributions.png) ·
[Correlations](figures/02_feature_correlations.png)
