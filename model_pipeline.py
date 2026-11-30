"""Fit and compare reproducible Gaussian mixtures on real customer snapshots."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import argparse
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.io import savemat
from scipy.optimize import linear_sum_assignment
from scipy.special import xlogy
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from data_pipeline import CORE, EARLY, FOUR, ISD, RESULTS, SNAPSHOT, WINDOW_DAYS, output, write_json

SEED = 352
COVARIANCES = ["full", "tied", "diag", "spherical"]
SPECS = {"rfm4_all": FOUR, "rfm4_eligible": FOUR, "rfm5_eligible": FOUR + [ISD]}
PREPROCESS = ["log1p_standard", "log1p_robust", "raw_standard", "raw_robust"]
PRIMARY = PREPROCESS[0]
K_LIMITS = [8, 12, 16, 20]
REG = 1e-5
GRID_STARTS = 4
FINAL_STARTS = 16
BOOTSTRAPS = 30
RANK = {"bic": (.25, True), "aic": (.10, True), "holdout_loglik": (.25, False),
        "silhouette": (.20, False), "davies_bouldin": (.10, True),
        "calinski_harabasz": (.10, False)}
PREPARED = RESULTS / "prepared"
BACKEND_NAME = "scikit-learn"


def sample_for(spec, customers):
    if spec != "rfm4_all":
        return customers.loc[customers[ISD].notna()]
    return customers


def values(frame, features, preprocess):
    array = frame[features].to_numpy(dtype=float)
    return np.log1p(array) if preprocess.startswith("log1p") else array


def scaler_for(preprocess):
    return RobustScaler() if preprocess.endswith("robust") else StandardScaler()


def check_separation(x, labels):
    counts = np.unique(labels, return_counts=True)[1]
    if 1 < len(counts) < len(labels):
        return (silhouette_score(x, labels), davies_bouldin_score(x, labels),
                calinski_harabasz_score(x, labels), len(counts), int(counts.min()))
    return np.nan, np.nan, np.nan, len(counts), int(counts.min())


def fit_gmm(x, covariance, k, seed=SEED, starts=GRID_STARTS, iterations=300):
    return GaussianMixture(n_components=k, covariance_type=covariance, n_init=starts,
                           random_state=seed, reg_covar=REG, tol=1e-4, max_iter=iterations).fit(x)


def sweep(task):
    spec, preprocess, raw = task
    with threadpool_limits(limits=1):
        mode = np.log1p(raw) if preprocess.startswith("log1p") else raw
        train, test = train_test_split(mode, test_size=.25, random_state=SEED)
        scale = scaler_for(preprocess).fit(train)
        x, y = scale.transform(train), scale.transform(test)
        rows = []
        boundaries = []
        for covariance in COVARIANCES:
            metrics = []
            lower_k = 1
            for limit in K_LIMITS:
                for k in range(lower_k, limit + 1):
                    base = {"representation": spec, "preprocess": preprocess, "covariance": covariance,
                            "k": k, "train_n": len(x), "holdout_n": len(y)}
                    try:
                        model = fit_gmm(x, covariance, k)
                        sep = check_separation(y, model.predict(y))
                        result = {"aic": model.aic(x), "bic": model.bic(x),
                                  "train_loglik": model.score(x), "holdout_loglik": model.score(y),
                                  "silhouette": sep[0], "davies_bouldin": sep[1],
                                  "calinski_harabasz": sep[2], "holdout_groups": sep[3],
                                  "min_holdout_group": sep[4], "converged": bool(model.converged_),
                                  "iterations": model.n_iter_, "error": ""}
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        result = dict(aic=np.nan, bic=np.nan, converged=False, error=str(exc))
                    metrics.append({**base, **result})
                fit_ok = [row for row in metrics if np.isfinite(row["aic"])]
                aic_k = min(fit_ok, key=lambda row: row["aic"])["k"] if fit_ok else None
                bic_k = min(fit_ok, key=lambda row: row["bic"])["k"] if fit_ok else None
                # Expand if either minimum is at the edge or its curve is still decreasing there.
                decreasing = any(np.isfinite(metrics[-1][key]) and np.isfinite(metrics[-2][key]) and
                                 metrics[-1][key] < metrics[-2][key] for key in ("aic", "bic"))
                expand = limit in (aic_k, bic_k) or decreasing
                boundaries.append({"representation": spec, "preprocess": preprocess,
                                   "covariance": covariance, "k_upper": limit,
                                   "aic_min_k": aic_k, "bic_min_k": bic_k,
                                   "edge_improving": expand, "expanded": expand and limit < K_LIMITS[-1]})
                if not expand:
                    break
                lower_k = limit + 1
            rows.extend(metrics)
        print(f"Completed {spec}/{preprocess}: {len(rows)} fits", flush=True)
        return rows, boundaries


def rank_candidates(grid):
    ranked = grid[grid.converged & grid.k.gt(1) &
                  grid.holdout_groups.eq(grid.k) &
                  grid.min_holdout_group.ge(np.maximum(5, np.ceil(.01 * grid.holdout_n)))].copy()
    ranked["combined_rank"] = 0.
    for metric, (weight, ascending) in RANK.items():
        ranked["combined_rank"] += weight * ranked[metric].rank(pct=True, ascending=ascending)
    return ranked.sort_values(["combined_rank", "bic", "k"])


def align(reference, probabilities):
    # A common scoring set makes probabilistic columns comparable after permutation.
    target, origin = linear_sum_assignment(-(reference.T @ probabilities))
    return probabilities[:, origin[np.argsort(target)]]


def assignment_metrics(p):
    chosen = p.argmax(axis=1)
    if p.shape[1] == 1:
        gap = np.ones(len(p))
    else:
        largest_two = np.sort(p, axis=1)[:, -2:]
        gap = largest_two[:, 1] - largest_two[:, 0]
    return chosen, p.max(axis=1), gap, -xlogy(p, p).sum(axis=1)


def comparison(reference, probabilities):
    a = align(reference, probabilities)
    delta = np.abs(reference - a)
    return {
        "hard_ari": adjusted_rand_score(reference.argmax(1), a.argmax(1)),
        "aligned_label_agreement": np.mean(reference.argmax(1) == a.argmax(1)),
        "mean_absolute_posterior_delta": delta.mean(),
        "p95_row_max_posterior_delta": np.quantile(delta.max(1), .95),
    }


def quantiles(x, w, q):
    valid = np.isfinite(x) & (w > 0)
    if not valid.any():
        return np.full(len(q), np.nan)
    x, w = x[valid], w[valid]
    order = np.argsort(x)
    ordered_weights = w[order]
    if np.allclose(ordered_weights, ordered_weights[0], rtol=1e-12, atol=0):
        return np.quantile(x, q)
    return np.interp(q, (np.cumsum(ordered_weights) - .5 * ordered_weights) /
                     ordered_weights.sum(), x[order])


def publish_profiles(spec, sample, p, model):
    labels, max_p, gap, entropy = assignment_metrics(p)
    index = sample.index
    probabilities = pd.DataFrame(p, columns=[f"p_segment_{k + 1}" for k in range(p.shape[1])], index=index)
    output(probabilities, f"{spec}_membership", True)
    assignments = pd.DataFrame({"segment": labels + 1, "max_probability": max_p,
                                "top_two_gap": gap, "entropy_nats": entropy,
                                "normalized_entropy": entropy / np.log(p.shape[1]),
                                "ambiguous_max_lt_0_70": max_p < .70,
                                "ambiguous_gap_lt_0_20": gap < .20}, index=index)
    output(assignments, f"{spec}_assignments", True)
    rows = []
    group_info = []
    for k in range(p.shape[1]):
        in_group = labels == k
        group_info.append({
            "segment": k + 1, "hard_customers": int(in_group.sum()),
            "hard_share": in_group.mean(), "weighted_customers": p[:, k].sum(),
            "weighted_share": p[:, k].mean(), "mixture_weight": model.weights_[k],
            "hard_member_mean_max_p": max_p[in_group].mean() if in_group.any() else np.nan,
            "hard_member_p10_max_p": np.quantile(max_p[in_group], .10) if in_group.any() else np.nan,
            "hard_member_median_entropy": np.median(entropy[in_group]) if in_group.any() else np.nan,
            "hard_member_ambiguous_share": np.mean(max_p[in_group] < .70) if in_group.any() else np.nan,
        })
        for mode, weights in [("hard", in_group.astype(float)), ("posterior_weighted", p[:, k])]:
            for feature in CORE + ["mean_interval_days", "purchase_units", "return_invoices",
                                    "cancellation_invoices", "partial_net_gbp"]:
                x = sample[feature].to_numpy(dtype=float)
                valid = np.isfinite(x)
                mass = weights[valid].sum()
                mean = median = sd = q10 = q25 = q75 = q90 = standardized = np.nan
                if mass > 0:
                    mean = np.average(x[valid], weights=weights[valid])
                    sd = np.sqrt(np.average((x[valid] - mean)**2, weights=weights[valid]))
                    q10, q25, median, q75, q90 = quantiles(x, weights, [.1, .25, .5, .75, .9])
                    reference_sd = np.std(x[valid], ddof=1)
                    if reference_sd > 0:
                        standardized = (mean - x[valid].mean()) / reference_sd
                rows.append({"segment": k + 1, "method": mode, "feature": feature,
                             "observed_customer_mass": mass, "mean": mean, "median": median,
                             "sd": sd, "p10": q10, "p25": q25, "p75": q75, "p90": q90,
                             "standardized_mean_difference": standardized})
    profile = pd.DataFrame(rows)
    sizes = pd.DataFrame(group_info)
    output(profile, f"{spec}_profiles")
    output(sizes, f"{spec}_segment_sizes")
    return profile, sizes, assignments


def refit(sample, features, preprocess, chosen, seed=SEED, starts=FINAL_STARTS):
    a = values(sample, features, preprocess)
    scale = scaler_for(preprocess).fit(a)
    x = scale.transform(a)
    return scale, x, fit_gmm(x, chosen.covariance, int(chosen.k), seed, starts, iterations=500)


def stability(spec, features, x, model, p, customer_ids):
    rows = []
    mean_vectors = []
    weight_vectors = []
    delta_by_customer = []
    generator = np.random.default_rng(SEED)
    for method, reps in [("initialization", 12), ("bootstrap", BOOTSTRAPS)]:
        for draw in range(reps):
            if method == "initialization":
                sample = x
                starts = 1
            else:
                sample = x[generator.integers(0, len(x), len(x))]
                starts = 4
            trial = fit_gmm(sample, model.covariance_type, model.n_components,
                            SEED + 1 + draw, starts, iterations=500)
            other = trial.predict_proba(x)
            scores = comparison(p, other)
            rows.append({"representation": spec, "method": method, "replicate": draw,
                         "converged": trial.converged_, "iterations": trial.n_iter_, **scores})
            if method == "bootstrap" and trial.converged_:
                target, origin = linear_sum_assignment(-(p.T @ other))
                order = origin[np.argsort(target)]
                mean_vectors.append(trial.means_[order])
                weight_vectors.append(trial.weights_[order])
                delta_by_customer.append(np.abs(p - other[:, order]).max(axis=1))
    if mean_vectors:
        summaries = []
        for parameter, draws, columns in [
                ("mean_scaled_space", np.asarray(mean_vectors), features),
                ("mixture_weight", np.asarray(weight_vectors)[..., None], ["weight"])]:
            bands = np.quantile(draws, [.025, .5, .975], axis=0)
            for k, feature in product(range(model.n_components), range(len(columns))):
                summaries.append({"segment": k + 1, "parameter": parameter, "feature": columns[feature],
                                  "replicates": len(draws), "bootstrap_q025": bands[0, k, feature],
                                  "bootstrap_median": bands[1, k, feature], "bootstrap_q975": bands[2, k, feature]})
        output(pd.DataFrame(summaries), f"{spec}_bootstrap_parameters")
        output(pd.DataFrame({"CustomerID": customer_ids, "mean_max_posterior_delta": np.mean(delta_by_customer, axis=0),
                             "p95_max_posterior_delta": np.quantile(delta_by_customer, .95, axis=0)}),
               f"{spec}_bootstrap_membership")
    return rows


def temporal(spec, features, early, late):
    past, future = sample_for(spec, early), sample_for(spec, late)
    candidates, bounds = sweep((spec, PRIMARY, past[features].to_numpy(dtype=float)))
    ranked = rank_candidates(pd.DataFrame(candidates))
    if ranked.empty:
        raise RuntimeError(f"No sufficiently represented temporal candidate for {spec}")
    chosen = ranked.iloc[0]
    s, train, m = refit(past, features, PRIMARY, chosen)
    test = s.transform(values(future, features, PRIMARY))
    predicted = m.predict(test)
    seps = check_separation(test, predicted)
    common = past.index.intersection(future.index)
    change = np.mean(m.predict(s.transform(values(past.loc[common], features, PRIMARY))) !=
                     m.predict(s.transform(values(future.loc[common], features, PRIMARY)))) if len(common) else np.nan
    metrics = {"representation": spec, "k": int(chosen.k), "covariance": chosen.covariance,
            "earlier_snapshot": str(EARLY.date()),
            "later_snapshot": str(SNAPSHOT.date()), "lookback_days": WINDOW_DAYS,
            "train_n": len(train), "later_n": len(test), "shared_customers": len(common),
            "converged": m.converged_, "early_loglik": m.score(train), "later_loglik": m.score(test),
            "later_silhouette": seps[0], "later_davies_bouldin": seps[1],
            "later_calinski_harabasz": seps[2], "later_min_group": seps[4],
            "shared_customer_label_change": change}
    return metrics, candidates, bounds


def run_temporal():
    assert EARLY <= SNAPSHOT - pd.Timedelta(days=WINDOW_DAYS)
    early, late = [pd.read_pickle(PREPARED / f"{name}.pkl") for name in ("early", "late")]
    assert early.last_purchase.max() < late.first_purchase.min()
    runs = [temporal(spec, features, early, late) for spec, features in SPECS.items()]
    output(pd.DataFrame([row for row, _, _ in runs]), "temporal_validation")
    output(pd.DataFrame([row for _, grid, _ in runs for row in grid]), "temporal_gmm_grid")
    output(pd.DataFrame([row for _, _, bounds in runs for row in bounds]), "temporal_search_bounds")


def kmeans_baseline(spec, sample, features, max_k):
    a = values(sample, features, PRIMARY)
    train, test = train_test_split(a, test_size=.25, random_state=SEED)
    scale = scaler_for(PRIMARY).fit(train)
    x, y = scale.transform(train), scale.transform(test)
    rows = []
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=16, random_state=SEED).fit(x)
        metrics = check_separation(y, km.predict(y))
        rows.append({"representation": spec, "k": k, "train_inertia": km.inertia_,
                     "silhouette": metrics[0], "davies_bouldin": metrics[1],
                     "calinski_harabasz": metrics[2], "holdout_groups": metrics[3],
                     "min_holdout_group": metrics[4]})
    return rows


def run(workers, initializer=None, initargs=()):
    customers = pd.read_pickle(PREPARED / "customers.pkl")
    tasks = [(spec, prep, sample_for(spec, customers)[features].to_numpy(dtype=float))
             for (spec, features), prep in product(SPECS.items(), PREPROCESS)]
    if workers == 1:
        results = list(map(sweep, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=initargs) as pool:
            results = list(pool.map(sweep, tasks))
    grid = pd.DataFrame([row for rows, _ in results for row in rows])
    output(grid, "gmm_grid")
    boundary = pd.DataFrame([row for _, rows in results for row in rows])
    output(boundary, "gmm_search_bounds")
    selection, stability_rows, km_rows, sensitivity, ablation = [], [], [], [], []
    summary = {}
    final_probabilities = {}
    for spec, features in SPECS.items():
        sample = sample_for(spec, customers)
        grouped = grid.loc[grid.representation.eq(spec)]
        preferred = None
        for prep in PREPROCESS:
            ranked = rank_candidates(grouped.loc[grouped.preprocess.eq(prep)])
            if ranked.empty:
                raise RuntimeError(f"No converged, adequately represented candidate for {spec}/{prep}")
            output(ranked, f"{spec}_{prep}_ranked")
            chosen = ranked.iloc[0]
            selection.append(chosen)
            if prep == PRIMARY:
                preferred = chosen
                scale, x, model = refit(sample, features, prep, chosen)
                if not model.converged_:
                    raise RuntimeError(f"Final fit for {spec} did not converge")
                p = model.predict_proba(x)
                assert np.allclose(p.sum(axis=1), 1, atol=1e-12, rtol=0)
                final_probabilities[spec] = (sample.index, p)
                output(pd.DataFrame({"iteration": np.arange(model.n_iter_) + 1,
                                     "lower_bound": model.lower_bounds_}), f"{spec}_em_history")
                profile, sizes, assignments = publish_profiles(spec, sample, p, model)
                stability_rows.extend(stability(spec, features, x, model, p, sample.index))
                km_rows.extend(kmeans_baseline(spec, sample, features, int(grouped.k.max())))
                write_json({"features": features, "preprocess": prep, "center": scale.mean_.tolist(),
                            "scale": scale.scale_.tolist(), "covariance_type": model.covariance_type,
                            "weights": model.weights_.tolist(), "means": model.means_.tolist(),
                            "covariances": model.covariances_.tolist(), "converged": model.converged_,
                            "iterations": model.n_iter_, "regularization": REG, "seed": SEED},
                           f"{spec}_model")
                if spec == "rfm4_all" and BACKEND_NAME == "scikit-learn":
                    savemat(RESULTS / "matlab_parity_input.mat", {
                        "X": x, "covariance_type": model.covariance_type,
                        "weights": model.weights_, "means": model.means_, "covariances": model.covariances_,
                        "reference_posterior": p, "reference_density": model.score_samples(x),
                        "reference_bic": model.bic(x), "reference_aic": model.aic(x), "regularization": REG})
                summary[spec] = {"customers": len(sample), "k": int(chosen.k),
                                 "covariance": chosen.covariance,
                                 "ambiguous_max_share": float(assignments.ambiguous_max_lt_0_70.mean()),
                                 "ambiguous_gap_share": float(assignments.ambiguous_gap_lt_0_20.mean()),
                                 "median_entropy_nats": float(assignments.entropy_nats.median()),
                                 "median_max_probability": float(assignments.max_probability.median()),
                                 "em_iterations": int(model.n_iter_),
                                 "smallest_hard_segment": int(sizes.hard_customers.min())}
            else:
                _, alternative_x, alternate = refit(sample, features, prep, chosen)
                alternative_p = alternate.predict_proba(alternative_x)
                label_ari = adjusted_rand_score(p.argmax(1), alternative_p.argmax(1))
                sensitivity.append({"representation": spec, "treatment": prep, "k": int(chosen.k),
                                    "converged": alternate.converged_, "hard_ari": label_ari,
                                    "mean_absolute_posterior_delta": (
                                        comparison(p, alternative_p)["mean_absolute_posterior_delta"]
                                        if p.shape[1] == alternative_p.shape[1] else np.nan)})

        trimmed = sample.loc[sample.gross_gbp.le(sample.gross_gbp.quantile(.99))]
        trimmed_scale, _, trimmed_model = refit(trimmed, features, PRIMARY, preferred)
        trimmed_p = trimmed_model.predict_proba(trimmed_scale.transform(values(sample, features, PRIMARY)))
        sensitivity.append({"representation": spec, "treatment": "exclude_top_1pct_gross_from_fit",
                            "k": int(preferred.k), "converged": trimmed_model.converged_,
                            **comparison(p, trimmed_p)})
        for dropped in features:
            subset = [feature for feature in features if feature != dropped]
            _, alternative_x, reduced = refit(sample, subset, PRIMARY, preferred)
            ablation.append({"representation": spec, "dropped_feature": dropped,
                             "converged": reduced.converged_, **comparison(p, reduced.predict_proba(alternative_x))})

    matched_index, p4 = final_probabilities["rfm4_eligible"]
    extended_index, p5 = final_probabilities["rfm5_eligible"]
    assert matched_index.equals(extended_index)
    summary["same_cohort_4_vs_5_ari"] = float(adjusted_rand_score(p4.argmax(1), p5.argmax(1)))
    output(pd.DataFrame(selection), "gmm_selected_specifications")
    output(pd.DataFrame(stability_rows), "gmm_stability")
    output(pd.DataFrame(sensitivity), "preprocessing_and_outlier_sensitivity")
    output(pd.DataFrame(ablation), "feature_ablation")
    output(pd.DataFrame(km_rows), "kmeans_baseline")
    write_json(summary, "research_summary")
    write_json({"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "gmm_backend": BACKEND_NAME,
                "seed": SEED, "grid_starts": GRID_STARTS, "final_starts": FINAL_STARTS,
                "bootstrap_replicates": BOOTSTRAPS, "primary_rank_weights": RANK,
                "grid_k_limits": K_LIMITS}, "model_run_metadata")
    print("Modeling completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--temporal", action="store_true", help="Run the independent temporal study")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.temporal:
            run_temporal()
        else:
            run(args.workers)
