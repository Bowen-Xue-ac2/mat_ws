"""Test frozen UCI models against later, unseen Katcher's customers."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score, roc_curve)
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SPECS = ["rfm4_all", "rfm4_eligible", "rfm5_eligible"]
BACKENDS = ["python", "matlab"]
FREQ = "frequency_invoices"
REC = "recency_days"
BOOTSTRAPS = 500
SEED = 352


def cohort(frame, spec):
    if spec == "rfm4_all":
        return frame
    return frame.loc[frame.interval_sd_days.notna()]


def frozen(release, backend, spec):
    directory = release / "results"
    if backend == "matlab":
        directory = directory / "matlab"
    path = directory / f"{spec}_model.json"
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def transformed(m, frame):
    assert m["preprocess"] == "log1p_standard"
    x = frame[m["features"]].to_numpy(dtype=float)
    assert np.isfinite(x).all() and (x >= 0).all()
    return (np.log1p(x) - m["center"]) / m["scale"]


def score(m, frame, backend):
    x = transformed(m, frame)
    kind = m["covariance_type"]
    weights = np.asarray(m["weights"])
    means = np.asarray(m["means"])
    cov = np.asarray(m["covariances"])
    if backend == "python":
        model = GaussianMixture(n_components=len(weights), covariance_type=kind)
        model.n_features_in_ = x.shape[1]
        model.weights_, model.means_, model.covariances_ = weights, means, cov
        model.precisions_cholesky_ = _compute_precision_cholesky(cov, kind)
        return model.predict_proba(x), model.score_samples(x)
    from matlab_backend import _engine, matrix
    if kind == "full":
        cov = np.moveaxis(cov, 0, 2)
    p, density = _engine.feval("predict_retail_gmm", matrix(x), kind, matrix(weights[:, None]),
                              matrix(means), matrix(cov), nargout=2)
    return np.asarray(p), np.asarray(density).ravel()


def metrics(y, p):
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
            "mean_risk": p.mean(), "observed_rate": y.mean()}


def top_share_results(y, predictions):
    for predictor, scores in predictions.items():
        ranked_scores = np.sort(scores)[::-1]
        for share in (.10, .20, .40):
            selected = round(share * len(y))
            cutoff = ranked_scores[selected - 1]
            above = scores > cutoff
            tied = scores == cutoff
            selected_from_tie = selected - int(above.sum())
            # Average only over random tie-breaking at the selection cutoff.
            expected_repeats = y[above].sum() + selected_from_tie * y[tied].mean()
            yield {"predictor": predictor, "selected_share": share, "selected_customers": selected,
                   "expected_repeat_customers": expected_repeats,
                   "observed_repeat_rate": expected_repeats / selected,
                   "tied_at_cutoff": int(tied.sum()), "selected_from_tie": selected_from_tie}


def frequency_observations(frequency, y):
    for group, mask in [("1", frequency == 1), ("2", frequency == 2),
                        ("3", frequency == 3), ("4+", frequency >= 4)]:
        yield {"prior_orders": group, "customers": int(mask.sum()),
               "repeat_customers": int(y[mask].sum()), "observed_repeat_rate": y[mask].mean()}


def soft_risk(p, y):
    # Jeffreys smoothing avoids exact 0 or 1 in sparsely represented components.
    return (p.T @ y + .5) / (p.sum(0) + 1)


def baselines(source, target):
    y, t = source.bought_again.to_numpy(), target.bought_again.to_numpy()
    predictions = {"UCI prevalence": np.full(len(target), y.mean())}
    for name, columns in [("UCI frequency-only logistic", [FREQ]),
                          ("UCI recency + frequency logistic", [REC, FREQ])]:
        model = make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED))
        model.fit(np.log1p(source[columns]), y)
        predictions[name] = model.predict_proba(np.log1p(target[columns]))[:, 1]
    return t, predictions


def bootstrap_delta(y, model, comparator):
    generator = np.random.default_rng(SEED)
    rows = []
    for _ in range(BOOTSTRAPS):
        idx = generator.integers(0, len(y), len(y))
        a, b, yy = model[idx], comparator[idx], y[idx]
        rows.append((roc_auc_score(yy, a) - roc_auc_score(yy, b),
                     brier_score_loss(yy, a) - brier_score_loss(yy, b)))
    q = np.quantile(rows, [.025, .975], axis=0)
    return {"auc_delta_lower": q[0, 0], "auc_delta_upper": q[1, 0],
            "brier_delta_lower": q[0, 1], "brier_delta_upper": q[1, 1]}


def reliability(y, p):
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.cut(frame.p, np.linspace(0, 1, 11), include_lowest=True)
    return frame.groupby("bin", observed=True).agg(n=("y", "size"),
        observed=("y", "mean"), predicted=("p", "mean")).reset_index(drop=True)


def figure(plot_data):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), layout="constrained")
    for row, (title, (y, risks)) in enumerate(plot_data.items()):
        for name, color in [("Frozen MATLAB GMM + UCI risks", "#1b7482"),
                            ("UCI frequency-only logistic", "#be722c"),
                            ("UCI recency + frequency logistic", "#725999")]:
            scores = risks[name]
            fpr, tpr, _ = roc_curve(y, scores)
            axes[row, 0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, scores):.3f})", color=color)
            cal = reliability(y, scores)
            axes[row, 1].plot(cal.predicted, cal.observed, marker="o", label=name, color=color)
        axes[row, 0].plot([0, 1], [0, 1], "--", color="#737373", linewidth=.8)
        axes[row, 1].plot([0, 1], [0, 1], "--", color="#737373", linewidth=.8)
        axes[row, 0].set(title=title, xlabel="False positive rate", ylabel="True positive rate")
        axes[row, 1].set(title=title, xlabel="Predicted probability", ylabel="Observed repurchase rate",
                         xlim=(0, 1), ylim=(0, 1))
        axes[row, 0].legend(fontsize=7)
    fig.suptitle("Katcher’s 28-day repurchase | frozen out-of-market validation")
    fig.savefig(RESULTS / "external_repurchasing.png", dpi=175, facecolor="white")
    plt.close(fig)


def run(release, matlab_root):
    sys.path.insert(0, str(release))
    import matlab_backend
    matlab_backend.start(matlab_root)
    src = pd.read_pickle(RESULTS / "source_landmarks.pkl")
    tgt = pd.read_pickle(RESULTS / "target_landmark.pkl")
    assert tgt.CustomerID.is_unique
    rows, shift, risk, split, intervals, hashes = [], [], [], [], [], {}
    shortlist, frequency_groups = [], []
    plot_data = {}
    for spec in SPECS:
        source, target = cohort(src, spec), cohort(tgt, spec)
        y, predictions = baselines(source, target)
        ys = source.bought_again.to_numpy()
        for backend in BACKENDS:
            m, hash_ = frozen(release, backend, spec)
            hashes[f"{backend}/{spec}"] = hash_
            p_source, d_source = score(m, source, backend)
            p_target, d_target = score(m, target, backend)
            assert (np.isfinite(d_target).all() and
                    np.allclose(p_target.sum(1), 1, atol=1e-12, rtol=0))
            q = soft_risk(p_source, ys)
            forecasts = p_target @ q
            name = f"Frozen {backend.capitalize() if backend == 'python' else 'MATLAB'} GMM + UCI risks"
            predictions[name] = forecasts
            labels, confidence = p_target.argmax(1), p_target.max(1)
            source_floor = np.quantile(d_source, .05)
            outside = d_target < source_floor
            shift.append({"representation": spec, "backend": backend, "source_n": len(source),
                          "target_n": len(target), "components": len(q),
                          "source_p05_log_density": source_floor,
                          "source_median_log_density": np.median(d_source),
                          "target_median_log_density": np.median(d_target),
                          "target_share_below_source_p05": outside.mean(),
                          "target_median_max_p": np.median(confidence),
                          "target_median_entropy": np.median(-xlogy(p_target, p_target).sum(1)),
                          "target_max_p_below_070": np.mean(confidence < .70),
                          "high_confidence_outside_support_share": np.mean(confidence[outside] >= .9)
                          if outside.any() else np.nan})
            if spec == "rfm4_all":
                split.append({"backend": backend, "ari_against_single_invoice_flag":
                              adjusted_rand_score(labels, target[FREQ].eq(1))})
            for k, group_risk in enumerate(q):
                target_mass = p_target[:, k].sum()
                risk.append({"representation": spec, "backend": backend, "component": k + 1,
                             "source_soft_count": p_source[:, k].sum(),
                             "source_28d_risk": group_risk,
                             "target_hard_count": int(np.sum(labels == k)),
                             "target_soft_count": target_mass,
                             "target_soft_observed_28d_rate":
                                 float(p_target[:, k] @ y / target_mass) if target_mass else np.nan})
        for name, pred in predictions.items():
            rows.append({"representation": spec, "predictor": name, "target_n": len(y), **metrics(y, pred)})
        if spec == "rfm4_all":
            frequency = target[FREQ].to_numpy()
            shortlist.extend(top_share_results(y, {
                "Random selection": np.zeros(len(y)),
                "Historical order count": frequency,
                **{name: pred for name, pred in predictions.items() if name.startswith("Frozen")},
            }))
            frequency_groups.extend(frequency_observations(frequency, y))
        for name in [i for i in predictions if i.startswith("Frozen")]:
            for comp in ["UCI frequency-only logistic", "UCI recency + frequency logistic"]:
                intervals.append({
                    "representation": spec, "predictor": name, "comparator": comp, "replicates": BOOTSTRAPS,
                    "auc_delta": roc_auc_score(y, predictions[name]) - roc_auc_score(y, predictions[comp]),
                    "brier_delta": brier_score_loss(y, predictions[name]) - brier_score_loss(y, predictions[comp]),
                    **bootstrap_delta(y, predictions[name], predictions[comp])})
        if spec in ("rfm4_all", "rfm5_eligible"):
            plot_data[spec] = (y, predictions)
        print(f"Validated frozen models on {len(y):,} customers for {spec}", flush=True)
    for name, records in [("prediction_metrics", rows), ("density_and_membership", shift),
                          ("component_risk_transport", risk), ("frequency_split", split),
                          ("paired_bootstrap", intervals), ("top_share_results", shortlist),
                          ("frequency_observations", frequency_groups)]:
        pd.DataFrame(records).to_csv(RESULTS / (name + ".csv"), index=False, float_format="%.12g")
    version = subprocess.check_output(["git", "-C", str(release), "rev-parse", "HEAD"],
                                      text=True).strip()
    (RESULTS / "frozen_model_manifest.json").write_text(json.dumps({
        "release_head_at_validation": version, "model_sha256": hashes, "bootstrap_seed": SEED,
        "matlab_release": matlab_backend._engine.version("-release")
    }, indent=2) + "\n", encoding="utf-8")
    figure(plot_data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--matlab-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.release.resolve(), args.matlab_root.resolve())
