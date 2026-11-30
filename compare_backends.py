"""Compare matched Python and MATLAB runs and generate MATLAB study figures."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import data_pipeline as data
from make_report import md
from model_pipeline import comparison
import visualize as plots


def read(root, name, **kwargs):
    return pd.read_csv(root / "tables" / f"{name}.csv", **kwargs)


def run(python_results):
    matlab = data.RESULTS / "matlab"
    rows = []
    for spec in plots.SPECS:
        a, b = (read(root, spec + "_membership", index_col="CustomerID")
                for root in (python_results, matlab))
        assert a.index.equals(b.index), f"Customer cohort mismatch for {spec}"
        p, q = a.to_numpy(), b.to_numpy()
        assert np.allclose(q.sum(1), 1, atol=1e-10, rtol=0)
        entry = {"representation": spec, "customers": len(a),
                 "python_k": p.shape[1], "matlab_k": q.shape[1],
                 "hard_ari": adjusted_rand_score(p.argmax(1), q.argmax(1))}
        if p.shape[1] == q.shape[1]:
            entry.update(comparison(p, q))
        rows.append(entry)
    matched = pd.DataFrame(rows)
    matched.to_csv(matlab / "tables/backend_comparison.csv", index=False)

    plots.RESULTS, plots.TABLES = matlab, matlab / "tables"
    plots.FIGURES = matlab / "figures"
    plots.FIGURES.mkdir(exist_ok=True)
    customers = read(python_results, "customer_features", index_col="CustomerID")
    assignments = {spec: plots.memberships(spec)[0] for spec in plots.SPECS}
    plots.selection_curves()
    plots.sizes_and_pca(customers, assignments)
    plots.profile_figures(customers, assignments)
    plots.uncertainty(assignments)

    chosen = read(matlab, "gmm_selected_specifications").query("preprocess == 'log1p_standard'")
    grid = read(matlab, "gmm_grid")
    temporal = read(matlab, "temporal_validation")
    edges = read(matlab, "gmm_search_bounds")
    stability = read(matlab, "gmm_stability").groupby(["representation", "method"]).agg(
        converged=("converged", "sum"), median_ari=("hard_ari", "median"),
        minimum_ari=("hard_ari", "min"),
        median_posterior_delta=("mean_absolute_posterior_delta", "median")).reset_index()
    summary = json.loads((matlab / "research_summary.json").read_text(encoding="utf-8"))
    counts = pd.DataFrame([{"representation": spec, "customers": summary[spec]["customers"],
                            "ambiguous_share_max_p_below_070": summary[spec]["ambiguous_max_share"],
                            "median_entropy_nats": summary[spec]["median_entropy_nats"]}
                           for spec in plots.SPECS])
    report = f"""# MATLAB model version

This version fits the mixtures from their own MATLAB initializations. The MATLAB Engine
calls the project's MATLAB EM implementation for the candidate grid, final fits, bootstrap
refits, temporal study and posterior evaluation. The two versions share the customer
snapshots, Python preprocessing, split rules, rank criteria, separation metrics, K-Means
baseline and reporting code. MATLAB seeds use MATLAB's RNG and K-means initialization.

## Selected results

The cross-sectional search evaluated {len(grid)} candidates. {int(grid.converged.sum())}
converged. {int((edges.k_upper.eq(20) & edges.edge_improving).sum())} configurations still
met the expansion rule at the preset K=20 cap.

{md(chosen[["representation", "covariance", "k", "aic", "bic", "holdout_loglik",
             "silhouette", "davies_bouldin", "calinski_harabasz"]])}

{md(counts)}

## Matched comparison with the Python version

Rows use identical customers within each representation. Adjusted Rand index compares
partitions independently of label order. Posterior differences are reported only when K
is equal, after a permutation that maximizes posterior overlap.

{md(matched)}

Different initializations and solver behavior can lead EM to different solutions. Agreement
between backends describes robustness under the studied specifications. Disagreement is
interpreted together with convergence, component sizes, and assignment uncertainty.

## Refit and temporal stability

{md(stability)}

{md(temporal[["representation", "k", "covariance", "train_n", "later_n", "later_loglik",
                "later_silhouette", "shared_customer_label_change"]])}

## Outputs

[Full candidate grid](tables/gmm_grid.csv) · [Selected specifications](tables/gmm_selected_specifications.csv) ·
[Backend comparison](tables/backend_comparison.csv) · [Outlier and transform sensitivity](tables/preprocessing_and_outlier_sensitivity.csv) ·
[Feature ablation](tables/feature_ablation.csv) · [Temporal results](tables/temporal_validation.csv) ·
[Four-feature profiles](tables/rfm4_all_profiles.csv) · [Five-feature profiles](tables/rfm5_eligible_profiles.csv) ·
[Profile heatmap](figures/06_cluster_profile_heatmap.png) · [Model selection curves](figures/03_model_selection.png) ·
[PCA visualization](figures/05_pca_segments.png)
"""
    (matlab / "STUDY.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-results", type=Path, default=data.RESULTS)
    run(parser.parse_args().python_results)
