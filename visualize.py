"""Generate the ten study figures and a transaction-level EDA figure."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from data_pipeline import FOUR, ISD, RESULTS, TABLES

FIGURES = RESULTS / "figures"
CORE = FOUR + [ISD]
LABELS = {"recency_days": "Recency (days)", "frequency_invoices": "Frequency (invoices)",
          "gross_gbp": "Gross spend (GBP)", "sku_breadth": "SKU breadth (count)",
          "interval_sd_days": "Purchase interval SD (days)"}
SPECS = ["rfm4_all", "rfm4_eligible", "rfm5_eligible"]
DISPLAY = ["RFM4 • all", "RFM4 • eligible", "RFM5 • eligible"]
TAB20 = list(plt.get_cmap("tab20").colors)
COLORS = TAB20[::2] + TAB20[1::2]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.axisbelow": True, "grid.alpha": .24})


def table(name, **options):
    return pd.read_csv(TABLES / f"{name}.csv", **options)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=175, facecolor="white")
    plt.close(fig)


def distribution(customers):
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, feature in zip(axs.flat, CORE):
        data = np.log1p(customers[feature].dropna())
        ax.hist(data, bins=45, color="#217b85", edgecolor="white", linewidth=.3)
        ax.set(title=LABELS[feature], xlabel="log(1 + value in indicated units)", ylabel="Customers")
    axs.flat[-1].axis("off")
    missing = customers[ISD].isna().mean()
    axs.flat[-1].text(.04, .68, f"Interval SD unavailable\n{missing:.1%} of customers\n\n"
                              "Campaign percentage\nUnavailable for all customers",
                      fontsize=12, va="center")
    fig.suptitle("Customer feature distributions and availability")
    save(fig, "01_feature_distributions")


def heatmap(ax, frame, bound, title, xlabel=None):
    image = ax.imshow(frame.to_numpy(), cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(frame.index)), frame.index)
    ax.set(title=title, xlabel=xlabel)
    for row, col in np.ndindex(frame.shape):
        value = frame.iloc[row, col]
        if np.isfinite(value):
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > .61 * bound else "#172331", fontsize=8)
    return image


def correlations():
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    for ax, method in zip(axs, ["pearson", "spearman"]):
        frame = table(f"feature_correlation_{method}", index_col=0).rename(index=LABELS, columns=LABELS)
        image = heatmap(ax, frame, 1, method.title())
    fig.colorbar(image, ax=axs.tolist(), label="Correlation")
    fig.suptitle("Customer-feature correlations | observed pairs")
    save(fig, "02_feature_correlations")


def selection_curves():
    grid = table("gmm_grid")
    selected = table("gmm_selected_specifications")
    fig, axs = plt.subplots(3, 2, figsize=(12, 11), layout="constrained")
    for row, (spec, title) in enumerate(zip(SPECS, DISPLAY)):
        subset = grid[(grid.representation == spec) & (grid.preprocess == "log1p_standard")]
        pick = selected[(selected.representation == spec) & (selected.preprocess == "log1p_standard")].iloc[0]
        for ax, metric in zip(axs[row], ["aic", "bic"]):
            for i, (cov, data) in enumerate(subset.groupby("covariance", sort=False)):
                ax.plot(data.k, data[metric], marker=".", label=cov, color=COLORS[i])
            ax.axvline(pick.k, color="#606060", linestyle="--", linewidth=1, label="multimetric K")
            ax.scatter([pick.k], [pick[metric]], marker="D", s=30, color="#25313d", zorder=3)
            ax.set(title=title, xlabel="Gaussian components K", ylabel=metric.upper())
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y")
    axs[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("GMM model selection | training AIC and BIC")
    save(fig, "03_model_selection")


def memberships(spec):
    a = table(f"{spec}_assignments", index_col="CustomerID")
    p = table(f"{spec}_membership", index_col="CustomerID")
    assert a.index.equals(p.index)
    assert np.allclose(p.sum(axis=1), 1, atol=1e-9, rtol=0)
    return a, p


def sizes_and_pca(customers, assignments):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, spec, title in zip(axs, [SPECS[0], SPECS[2]], [DISPLAY[0], DISPLAY[2]]):
        data = table(f"{spec}_segment_sizes")
        ax.bar(data.segment - .17, data.hard_customers, .34, color="#217b85", label="Hard count")
        ax.bar(data.segment + .17, data.weighted_customers, .34, color="#e7a343", label="Posterior mass")
        ax.set(title=title, xlabel="Segment", ylabel="Customers or customer-equivalents", xticks=data.segment)
        ax.legend()
    fig.suptitle("Segment sizes")
    save(fig, "04_segment_sizes")

    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    for ax, spec, title in zip(axs, [SPECS[0], SPECS[2]], [DISPLAY[0], DISPLAY[2]]):
        assigned = assignments[spec]
        model = json.loads((RESULTS / f"{spec}_model.json").read_text(encoding="utf-8"))
        values = np.log1p(customers.loc[assigned.index, model["features"]].to_numpy())
        x = (values - model["center"]) / model["scale"]
        pca = PCA(n_components=2, svd_solver="full")
        points = pca.fit_transform(x)
        for segment in sorted(assigned.segment.unique()):
            part = points[assigned.segment == segment]
            ax.scatter(part[:, 0], part[:, 1], s=8, alpha=.45, color=COLORS[segment-1],
                       label=f"S{segment}", linewidths=0)
        explain = pca.explained_variance_ratio_
        ax.set(title=title, xlabel=f"PC1 ({explain[0]:.1%} variance)",
               ylabel=f"PC2 ({explain[1]:.1%} variance)")
        ax.legend(markerscale=1.6, ncol=3, fontsize=7)
    fig.suptitle("PCA projection of the fitted feature space")
    save(fig, "05_pca_segments")


def profile_figures(customers, assignments):
    spec = "rfm5_eligible"
    profile = table(f"{spec}_profiles")
    z = profile[profile.feature.isin(CORE)].pivot(
        index="segment", columns=["method", "feature"], values="standardized_mean_difference")
    soft = z["posterior_weighted"][CORE].rename(columns=LABELS)
    soft.index = [f"S{k}" for k in soft.index]
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    imagem = heatmap(ax, soft, max(1, np.nanmax(np.abs(soft.to_numpy()))),
                     "RFM5 eligible | posterior-weighted profiles")
    fig.colorbar(imagem, ax=ax, label="Mean deviation (eligible-cohort SD)")
    save(fig, "06_cluster_profile_heatmap")

    join = customers.join(assignments[spec][["segment"]], how="inner")
    segments = sorted(join.segment.unique())
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, feature in zip(axs.flat, CORE):
        groups = [np.log1p(join.loc[join.segment.eq(k), feature].dropna()) for k in segments]
        boxes = ax.boxplot(groups, tick_labels=[f"S{k}" for k in segments],
                           showfliers=False, patch_artist=True)
        for k, box in enumerate(boxes["boxes"]):
            box.set_facecolor(COLORS[k])
        ax.set(title=LABELS[feature], xlabel="Hard segment", ylabel="log(1 + feature value)")
    axs.flat[-1].axis("off")
    fig.suptitle("RFM5 eligible | within-segment feature distributions (fliers hidden)")
    save(fig, "07_feature_distributions_by_segment")

    fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, feature in zip(axs.flat, CORE):
        ax.axvline(0, color="#8d96a0", linewidth=1)
        hard, posterior = z["hard"][feature], z["posterior_weighted"][feature]
        ax.hlines(z.index, np.minimum(hard, posterior), np.maximum(hard, posterior), color="#aaaaaa")
        ax.scatter(hard, z.index, label="Hard mean", color="#217b85", marker="o")
        ax.scatter(posterior, z.index, label="Weighted mean", color="#be722c", marker="x")
        ax.set(title=LABELS[feature], xlabel="Mean deviation (eligible-cohort SD)",
               ylabel="Segment", yticks=z.index)
    axs.flat[0].legend(fontsize=8)
    axs.flat[-1].axis("off")
    fig.suptitle("RFM5 eligible | hard and posterior-weighted profiles")
    save(fig, "10_hard_vs_weighted_profiles")


def uncertainty(assignments):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    keys = ["max_probability", "top_two_gap"]
    labels = ["Maximum posterior probability", "Top-two probability difference"]
    for row, (spec, title) in enumerate(zip([SPECS[0], SPECS[2]], [DISPLAY[0], DISPLAY[2]])):
        for ax, key, name, cutoff in zip(axs[row], keys, labels, [.70, .20]):
            ax.hist(assignments[spec][key], bins=np.linspace(0, 1, 31),
                    color="#217b85", edgecolor="white")
            ax.axvline(cutoff, linestyle="--", color="#a44c32", label=f"Descriptive cutoff {cutoff:.2f}")
            ax.set(title=title, xlabel=name, ylabel="Customers", xlim=(0, 1))
            ax.legend(fontsize=8)
    fig.suptitle("Membership probability and assignment margins")
    save(fig, "08_membership_confidence")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, spec, title in zip(axs, [SPECS[0], SPECS[2]], [DISPLAY[0], DISPLAY[2]]):
        ax.hist(assignments[spec].normalized_entropy, bins=np.linspace(0, 1, 31),
                color="#70589a", edgecolor="white")
        ax.set(title=title, xlabel="Membership entropy / log(K)", ylabel="Customers", xlim=(0, 1))
    fig.suptitle("Customer assignment entropy")
    save(fig, "09_membership_entropy")


def transaction_eda():
    months = table("transactions_monthly")
    saved = RESULTS / "prepared"
    observed = pd.read_pickle(saved / "observed.pkl")
    baskets = pd.read_pickle(saved / "baskets.pkl")
    tx = pd.read_pickle(saved / "purchases.pkl")
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained")
    axs[0, 0].plot(months.month, months.purchase_lines, label="Purchase lines", color="#217b85")
    axs[0, 0].plot(months.month, months.observed_lines, label="All deduplicated lines", color="#57566e")
    axs[0, 0].set(title="Monthly transaction volume", xlabel="Month (final month partial)", ylabel="Lines")
    axs[0, 0].legend(fontsize=7)
    axs[0, 1].plot(months.month, months.cancellation_lines, label="Cancellation lines", color="#a44c32")
    axs[0, 1].plot(months.month, months.return_lines, label="Validated goods returns", color="#70589a")
    axs[0, 1].set(title="Cancellations and returns", xlabel="Month (final month partial)", ylabel="Lines")
    axs[0, 1].legend(fontsize=7)
    axs[0, 2].plot(months.month, months.purchasing_known_customers, color="#217b85")
    axs[0, 2].set(title="Monthly active buyers", xlabel="Month (final month partial)",
                  ylabel="Distinct known customer IDs")
    for ax in axs[0]:
        ax.tick_params(axis="x", labelrotation=60, labelsize=7)
    for ax, values, title, label, unit in [
        (axs[1, 0], observed.Quantity, "Observed transaction quantity", "signed log1p(units)", "Lines"),
        (axs[1, 1], tx.UnitPrice, "Positive goods-purchase unit price", "log1p(GBP / unit)", "Lines"),
        (axs[1, 2], baskets.gross_gbp, "Valid purchase basket value", "log1p(GBP)", "Invoices")]:
        ax.hist(np.sign(values) * np.log1p(np.abs(values)), bins=50, color="#217b85")
        ax.set(title=title, xlabel=label, ylabel=unit, yscale="log")
    fig.suptitle("Online Retail | transaction and basket exploratory analysis")
    save(fig, "11_transaction_eda")


def run():
    FIGURES.mkdir(parents=True, exist_ok=True)
    customers = table("customer_features", index_col="CustomerID")
    assignments = {spec: memberships(spec)[0] for spec in SPECS}
    distribution(customers)
    correlations()
    selection_curves()
    sizes_and_pca(customers, assignments)
    profile_figures(customers, assignments)
    uncertainty(assignments)
    transaction_eda()
    print(f"Generated {len(list(FIGURES.glob('*.png')))} study figures", flush=True)


if __name__ == "__main__":
    run()
