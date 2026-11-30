# Feature dictionary

The observation unit is an identified customer with at least one valid merchandise purchase before the snapshot. The full-history snapshot is **2011-12-10 00:00**, the day after the final recorded transaction. The feature matrix preserves unavailable values as blanks.

| Dimension | Definition at customer level | Unit and evidence | Missingness and use |
|---|---|---|---|
| Recency (R) | Snapshot calendar date minus last valid purchase calendar date | Days, derived from InvoiceDate | Available with at least one valid purchase. Used in both representations. |
| Frequency (F) | Cardinality of distinct valid purchase InvoiceNo | Invoices, derived | Available with at least one valid purchase. Multiple rows in a basket contribute once. |
| Monetary (M) | Gross total `sum(Quantity × UnitPrice)` over valid purchases | GBP, derived | Available with at least one valid purchase. Gross enters the model. The matched-return-adjusted total is reported separately. |
| Depth (D) | Cardinality of distinct merchandise StockCode purchased | SKU count, derived measure of product breadth and proxy for category breadth | Available with at least one valid purchase. No independently verified category hierarchy is available. |
| Campaign Percentage (CP) | Campaign-linked gross spend divided by total gross spend, multiplied by 100 | Percentage, unavailable | No campaign, discount, or original/list price fields. The column is blank for everyone and excluded from modeling. |
| Interval SD (ISD) | Sort distinct purchase calendar dates. Let consecutive gaps in days be `g_j`. Calculate `sqrt(sum((g_j − mean(g))²)/(m − 1))` with `m` gaps | Days, derived | Requires at least three distinct days. Fewer days produce structural missingness. A zero from two or more equal gaps is valid. |

The other customer-level columns describe first and last purchase, purchase units and lines, distinct purchase days, mean purchase gap, observed merchandise return invoices and value, observed cancellation invoices, and partially matched net value. Refund allocation requires the same customer, cleaned SKU and unit price rounded to six decimals, a strictly earlier purchase timestamp, and sufficient remaining quantity in that purchase lot. Observed refund value includes unmatched valid goods returns. Partial net subtracts only the matched amount. Cancellation invoice counts can overlap the purchase-return behavior summaries.

The three representations are four features on all identified purchasers, four features on the ISD-eligible cohort, and five features on that identical eligible cohort. This separates cohort restriction from adding the interval feature. There is no imputation of structural ISD. Clickstream, browsing, and review features are also unavailable.

[Availability counts](results/tables/feature_availability.csv) · [Distributions](results/tables/customer_distribution.csv) · [Pearson](results/tables/feature_correlation_pearson.csv) · [Spearman](results/tables/feature_correlation_spearman.csv) · [Correlation pair counts](results/tables/feature_correlation_pair_counts.csv)
