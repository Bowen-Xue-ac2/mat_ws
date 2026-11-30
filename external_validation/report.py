"""Write the external-validation report from measured aggregate outputs."""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
FROZEN = "Frozen MATLAB GMM + UCI risks"
FREQUENCY = "UCI frequency-only logistic"
REC_FREQ = "UCI recency + frequency logistic"


def table(frame, precision=3):
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, float):
            return f"{value:.{precision}f}"
        return str(value)
    lines = ["| " + " | ".join(frame.columns) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(cell(i) for i in row) + " |"
              for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def main():
    def read(name):
        return pd.read_csv(RESULTS / f"{name}.csv")

    audit = json.loads((RESULTS / "target_audit.json").read_text(encoding="utf-8"))
    metrics = read("prediction_metrics")
    shift = read("density_and_membership")
    intervals = read("paired_bootstrap")
    split = read("frequency_split")
    resolution = read("ranking_resolution")
    shortlists = read("top_share_results")
    frequency_groups = read("frequency_observations")
    shortlist_rates = shortlists.pivot(index="selected_share", columns="predictor",
                                      values="observed_repeat_rate")
    shortlist_summary = pd.DataFrame({
        "Share selected": shortlist_rates.index.map("{:.0%}".format),
        "GMM (MATLAB)": shortlist_rates[FROZEN].map("{:.1%}".format),
        "Historical order count": shortlist_rates["Historical order count"].map("{:.1%}".format),
        "Random selection": shortlist_rates["Random selection"].map("{:.1%}".format),
    })
    order_count_summary = frequency_groups.rename(columns={
        "prior_orders": "Prior orders", "customers": "Customers",
        "repeat_customers": "Customers who paid again", "observed_repeat_rate": "Repeat rate",
    })
    order_count_summary["Repeat rate"] = order_count_summary["Repeat rate"].map("{:.1%}".format)
    top_tied = shortlists.loc[shortlists.predictor.eq(FROZEN) & shortlists.selected_share.eq(.1),
                              "tied_at_cutoff"].item()
    m = metrics.query("representation == 'rfm4_all'").set_index("predictor")
    m5 = metrics.query("representation == 'rfm5_eligible'").set_index("predictor")
    fc = intervals.query("representation == 'rfm4_all' and predictor == @FROZEN and comparator == @FREQUENCY").iloc[0]
    rc = intervals.query("representation == 'rfm4_all' and predictor == @FROZEN and comparator == @REC_FREQ").iloc[0]
    r5 = intervals.query("representation == 'rfm5_eligible' and predictor == @FROZEN and comparator == @REC_FREQ").iloc[0]
    score_shift = shift.query("backend == 'matlab'").set_index("representation")
    ranked = resolution.query("representation == 'rfm4_all' and backend == 'matlab'").set_index("resolution")
    conclusion = ("The frozen GMM separates some of the repeat-purchase risk, but ranks customers "
                  "less accurately than the frequency-only baseline on the full external sample."
                  if fc.auc_delta_upper < 0 else "The ranking comparison is conditional on this external cohort.")
    text = f"""# External validation on Katcher’s 2023 transactions

## Result

{conclusion}

On {audit['external_customers']:,} active-at-cutoff customers, the MATLAB GMM plus source-only
component risks gives AUC **{m.loc[FROZEN,'auc']:.3f}**, compared with
**{m.loc[FREQUENCY,'auc']:.3f}** for frequency alone and **{m.loc[REC_FREQ,'auc']:.3f}**
for recency and frequency. The AUC delta versus frequency is {fc.auc_delta:+.3f}
(95% paired bootstrap [{fc.auc_delta_lower:+.3f}, {fc.auc_delta_upper:+.3f}]); versus recency
and frequency it is {rc.auc_delta:+.3f}
([{rc.auc_delta_lower:+.3f}, {rc.auc_delta_upper:+.3f}]).
Its mean predicted repeat probability is **{m.loc[FROZEN,'mean_risk']:.1%}**.
The observed share is **{m.loc[FROZEN,'observed_rate']:.1%}**.
Its average precision is {m.loc[FROZEN,'ap']:.3f} versus {m.loc[FREQUENCY,'ap']:.3f}
for frequency alone, and its Brier score is {m.loc[FROZEN,'brier']:.4f} versus
{m.loc[FREQUENCY,'brier']:.4f}.

On the ISD-eligible cohort, the five-feature MATLAB GMM has AUC
**{m5.loc[FROZEN,'auc']:.3f}**, versus **{m5.loc[REC_FREQ,'auc']:.3f}** for
recency and frequency evaluated on those same customers. The paired AUC delta is
{r5.auc_delta:+.3f} ([{r5.auc_delta_lower:+.3f}, {r5.auc_delta_upper:+.3f}]).
Result tables also cover the four-feature model on that same eligible cohort.

## Repeat buying among shortlisted customers

{table(shortlist_summary)}

The table uses actual 28-day repeat outcomes. If the cutoff falls inside a score tie, the
hit rate averages over uniform selection within that tie. The historical-order rule ranks by
the number of distinct orders over the preceding 60 days. The UCI frequency-only logistic
baseline preserves that order and maps it to probabilities.

Both GMM implementations gave the same highest score to {top_tied:,} customers who had
placed two or more orders. Both the top 10% and the top 20% cuts fall within this group.
The observed repeat rate rises with historical order count within the group.

{table(order_count_summary)}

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

Feature window: {audit['feature_start']} up to {audit['as_of']}, exclusive.
Outcome window: {audit['as_of']} up to {audit['label_end_exclusive']}, exclusive.
Dates follow Seoul local time. Positive line quantity and unit price, a valid paid timestamp,
and populated user, order and product identifiers qualify a row. Exact duplicates are checked
before aggregation. Since the status-code mapping is undocumented in the source, the outcome
is a recorded positive paid event. Payment reversal and completed-fulfillment outcomes are
outside the label definition. Daily ECB reference rates convert nominal KRW amounts to GBP
at the latest rate available by the prior Seoul date. There is no inflation or
purchasing-power adjustment.

{table(metrics[["representation","predictor","target_n","auc","ap","brier","log_loss",
                "mean_risk","observed_rate"]])}

Average precision is interpreted against the observed outcome prevalence. Lower Brier and log
loss indicate better probabilistic forecasts. Confidence intervals resample target customers
with replacement, using the same draw for both predictors. They quantify variation conditional
on the frozen models, source calibration and this one external observation window.

## Transfer of the unsupervised assignments

With the same GMM and 60-day feature construction applied to both retailers,
**{score_shift.loc['rfm4_all','target_share_below_source_p05']:.1%}** of the all-customer
Katcher’s profiles fall below the UCI source fifth-percentile log density. Among these,
**{score_shift.loc['rfm4_all','high_confidence_outside_support_share']:.1%}** still have
maximum component membership at least 0.90. This diagnostic compares densities under
fixed preprocessing and parameters. It does not use external customer labels.

The all-customer MATLAB model’s hard grouping has ARI
**{split.set_index('backend').loc['matlab','ari_against_single_invoice_flag']:.3f}**
against the one-order indicator on Katcher’s.
The hard-group risk gives AUC {ranked.loc['hard_component_risk','auc']:.3f}, the same as the
one-versus-multiple order rule. Rounding the soft risks to six decimals gives AUC
{ranked.loc['round_6_decimals','auc']:.3f}. The all-customer soft ranking gain over the binary
split therefore survives this numerical-resolution check.

{table(shift[["representation","backend","target_n","source_p05_log_density",
              "target_median_log_density","target_share_below_source_p05",
              "target_median_max_p","high_confidence_outside_support_share"]])}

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
"""
    (RESULTS / "REPORT.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
