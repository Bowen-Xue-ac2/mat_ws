# Transaction cleaning report

## Scope and reconciliation

The original workbook has 541,909 observed rows and eight columns. All 541,909
rows reconcile into the exclusive dispositions below. Their precedence is applied in source order
by the cleaning script. Raw audit flags are overlapping and use the original workbook as their
denominator. [Source provenance](../SOURCE.md) · [Schema](tables/source_schema.csv)

**Customer feature input** contains 391,153 valid, identified purchase lines from
4,334 customers. **Transaction purchase EDA** includes 522,540 valid purchase
lines, retaining anonymous purchases where the customer ID is irrelevant. Of the 135,080 raw
rows without a usable customer ID, 131,387 still satisfy the purchase criteria.
Rows excluded from the customer purchase table can contribute cancellation and return measures.

| Disposition | Rows | Percent of raw |
| --- | --- | --- |
| retained_identified_purchase | 391,153 | 72.181 |
| missing_or_invalid_customer_id | 131,387 | 24.245 |
| cancellation_invoice | 9,251 | 1.707 |
| exact_duplicate_repeat | 5,268 | 0.972 |
| non_merchandise_or_unverified_stock_code | 2,354 | 0.434 |
| negative_quantity_other | 1,336 | 0.247 |
| zero_unit_price | 1,157 | 0.214 |
| nonstandard_invoice | 3 | 0.001 |

## Rules and audit

- Exact duplicates match all eight parsed source fields before case or whitespace normalization.
  The primary analysis retains the first row in each exact match group and drops 5,268 repeats.
  The workbook has no line-level key to distinguish true ledger repeats from identical separate
  sale lines. Keeping exact repeats changes identified gross spending by GBP 23,839.01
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
  8,506, with 7,140 partially or
  fully matched. Of GBP 471,750.71 observed return value,
  GBP 442,318.63 could be allocated and GBP 29,432.08 was left
  unmatched. The source lacks an original-invoice reference. Adjusted monetary value is partial.
- 522 valid purchase lines exceed the gross p99.9 threshold of
  GBP 750.00. The maximum is GBP 168,469.60.
  No transaction or customer is excluded from the primary analysis based on value alone.

[Overlapping audit counts and percentages](tables/cleaning_flags.csv) ·
[Exclusive dispositions](tables/cleaning_flow.csv) · [Stock code audit](tables/excluded_stock_codes.csv) ·
[Duplicate sensitivity](tables/duplicate_treatment.csv) · [Refund allocation](tables/return_matching.csv) ·
[Return customer coverage](tables/return_customer_coverage.csv) · [Extreme values](tables/transaction_extreme_values.csv)
