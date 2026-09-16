"""
Utilities for ephys analysis - helper functions and plotting functions
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# ==========================================================
# === HELPER FUNCTIONS ====================================
# ==========================================================

def flatten_array_of_arrays(arr):
    out = []
    for x in arr:
        if isinstance(x, (list, np.ndarray)):
            out.extend(list(x))
        elif pd.notna(x):
            out.append(float(x))
    return np.array(out, dtype=float)


def bootstrap_mean_ci(values, rng, n_bootstraps=2000):
    """Bootstrap 95% confidence interval for a sample mean."""
    values = np.asarray(values, dtype=float)
    means = np.empty(n_bootstraps, dtype=float)
    for i in range(n_bootstraps):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return np.percentile(means, [2.5, 97.5])


def regional_lick_movements(
    spike_times_ephys,
    spike_cluster_ids,
    region_unit_ids,
    selected_bouts,
    affine_a,
    affine_b,
    bin_s=0.1,
    smooth_sigma=3.0,
    svm_c=1.0,
    n_bootstraps=2000,
):
    """Measure lick-to-next-lick movement toward a regional SVM separator."""
    region_unit_ids = np.asarray(region_unit_ids, dtype=int)
    mask = np.isin(spike_cluster_ids, region_unit_ids)
    times = (affine_a * np.asarray(spike_times_ephys[mask], dtype=float) + affine_b).astype(np.float32)
    clusters = np.asarray(spike_cluster_ids[mask], dtype=np.int32)
    if len(times) == 0:
        raise ValueError("No spikes found for the requested region")

    edges = np.arange(
        min(b["first_lick"] for b in selected_bouts) - 1.0,
        max(b["last_lick"] for b in selected_bouts) + 1.0 + bin_s,
        bin_s,
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    units = np.unique(clusters)
    population = np.zeros((len(centers), len(units)), dtype=np.float32)
    for j, unit_id in enumerate(units):
        counts, _ = np.histogram(times[clusters == unit_id], bins=edges)
        population[:, j] = gaussian_filter1d(counts / bin_s, sigma=smooth_sigma)

    bout_mask = np.zeros(len(centers), dtype=bool)
    for bout in selected_bouts:
        i0 = np.argmin(np.abs(centers - bout["first_lick"]))
        i1 = np.argmin(np.abs(centers - bout["last_lick"]))
        i0, i1 = sorted((i0, i1))
        bout_mask[i0:i1 + 1] = True

    scaler = StandardScaler()
    scaled_bouts = scaler.fit_transform(population[bout_mask])
    lookup = np.full(len(centers), -1, dtype=int)
    lookup[np.flatnonzero(bout_mask)] = np.arange(len(scaled_bouts))
    last_points, green_points, red_points = [], [], []
    trajectory_records = []
    for bout in selected_bouts:
        i0 = np.argmin(np.abs(centers - bout["first_lick"]))
        i1 = np.argmin(np.abs(centers - bout["last_lick"]))
        i0, i1 = sorted((i0, i1))
        trajectory_idx = lookup[np.arange(i0, i1 + 1)]
        trajectory_idx = trajectory_idx[trajectory_idx >= 0]
        trajectory_path = scaled_bouts[trajectory_idx] if len(trajectory_idx) >= 2 else None
        trajectory_green = []
        trajectory_red = []
        last_idx = lookup[np.argmin(np.abs(centers - bout["last_lick"]))]
        if last_idx >= 0:
            last_points.append(scaled_bouts[last_idx])
        for lick in bout["rewarded"]:
            idx = lookup[np.argmin(np.abs(centers - lick))]
            if idx >= 0:
                green_points.append(scaled_bouts[idx])
                trajectory_green.append(scaled_bouts[idx])
        for lick in bout["nonrewarded"]:
            idx = lookup[np.argmin(np.abs(centers - lick))]
            if idx >= 0:
                red_points.append(scaled_bouts[idx])
                trajectory_red.append(scaled_bouts[idx])
        if trajectory_path is not None:
            trajectory_records.append({
                "path": trajectory_path,
                "green": np.asarray(trajectory_green),
                "red": np.asarray(trajectory_red),
            })

    last_points = np.asarray(last_points)
    green_points = np.asarray(green_points)
    red_points = np.asarray(red_points)
    other_points = np.vstack([red_points, green_points])
    X = np.vstack([last_points, other_points])
    y = np.r_[np.ones(len(last_points), dtype=int), np.zeros(len(other_points), dtype=int)]
    svm = LinearSVC(C=svm_c, class_weight="balanced", max_iter=20000).fit(X, y)
    normal = svm.coef_[0] / np.linalg.norm(svm.coef_[0])
    boundary = -svm.intercept_[0] / np.linalg.norm(svm.coef_[0])
    scaled_all = scaler.transform(population)
    normal_coordinate = scaled_all @ normal
    distance = np.abs(normal_coordinate - boundary)

    pca = PCA(n_components=min(3, scaled_bouts.shape[1])).fit(scaled_bouts)
    tangent = None
    for component in pca.components_:
        candidate = component - np.dot(component, normal) * normal
        if np.linalg.norm(candidate) > 1e-12:
            tangent = candidate / np.linalg.norm(candidate)
            break
    if tangent is None:
        raise ValueError("Could not construct the visual axis")
    visual_coordinate = scaled_all @ tangent
    project = lambda points: np.column_stack([points @ tangent, points @ normal])
    svm_view = {
        "green": project(green_points),
        "red": project(red_points),
        "blue": project(last_points),
        "trajectories": [
            {
                "path": project(record["path"]),
                "green": project(record["green"]) if len(record["green"]) else np.empty((0, 2)),
                "red": project(record["red"]) if len(record["red"]) else np.empty((0, 2)),
            }
            for record in trajectory_records
        ],
        "boundary": boundary,
        "margin": 1.0 / np.linalg.norm(svm.coef_[0]),
    }

    # Lick-aligned distance traces. A short window limits contamination from
    # neighboring licks. The group pre-lick mean becomes 0% change.
    relative_time = np.arange(-0.5, 0.6 + 0.5 * bin_s, bin_s)
    pre_mask = (relative_time >= -0.5) & (relative_time <= -0.1)
    distance_traces = {"Rewarded": [], "Non-rewarded": []}
    for bout in selected_bouts:
        for group, event_times in (
            ("Rewarded", bout["rewarded"]),
            ("Non-rewarded", bout["nonrewarded"]),
        ):
            for lick in event_times:
                lick = float(lick)
                sample_times = lick + relative_time
                if sample_times[0] < centers[0] or sample_times[-1] > centers[-1]:
                    continue
                trace = np.interp(sample_times, centers, distance)
                distance_traces[group].append(trace)
    for group, traces in distance_traces.items():
        traces = np.asarray(traces, dtype=float)
        baseline = traces[:, pre_mask].mean()
        if not np.isfinite(baseline) or baseline <= 1e-12:
            raise ValueError(f"Invalid pre-lick distance baseline for {group}")
        distance_traces[group] = 100.0 * (traces - baseline) / baseline
    distance_traces["time"] = relative_time

    lick_accumulation = {}
    for group, lick_key in (("Rewarded", "rewarded"),
                            ("Non-rewarded", "nonrewarded")):
        accumulation_rows = []
        for bout_number, bout in enumerate(selected_bouts):
            cumulative_count = 0
            licks = np.asarray(bout["all_licks"], dtype=float)
            for lick_index, lick in enumerate(licks, start=1):
                if not np.any(np.isclose(lick, bout[lick_key])):
                    continue
                cumulative_count += 1
                if np.isclose(lick, bout["last_lick"]):
                    continue
                accumulation_rows.append({
                    "bout": bout_number,
                    "cumulative_count": cumulative_count,
                    "lick_index": lick_index,
                    "elapsed_s": float(lick - licks[0]),
                    "distance": float(np.interp(lick, centers, distance)),
                })
        lick_accumulation[group] = pd.DataFrame(accumulation_rows)

    # Every classified lick-to-next-lick transition, indexed by the current
    # streak of consecutive non-rewarded licks. Rewarded licks reset it to 0.
    consecutive_rows = []
    for bout_number, bout in enumerate(selected_bouts):
        failure_streak = 0
        licks = np.asarray(bout["all_licks"], dtype=float)
        for lick_index, (lick, next_lick) in enumerate(zip(licks[:-1], licks[1:])):
            if np.any(np.isclose(lick, bout["rewarded"])):
                failure_streak = 0
            elif np.any(np.isclose(lick, bout["nonrewarded"])):
                failure_streak += 1
            else:
                # Invalid licks have no success/failure status. They are not
                # measured and do not reset the current failure streak.
                continue
            current_position = np.interp(lick, centers, normal_coordinate)
            next_position = np.interp(next_lick, centers, normal_coordinate)
            consecutive_rows.append({
                "bout": bout_number,
                "consecutive_failures": failure_streak,
                "licks_since_start": lick_index,
                # LinearSVC class 1 is the blue last-lick class, so increasing
                # normal coordinate always means movement toward that side.
                "signed_progress": float(next_position - current_position),
            })
    consecutive_failure_transitions = pd.DataFrame(consecutive_rows)

    # Same transition-wise signed progress, indexed by the total number of
    # rewarded licks observed since the beginning of the bout.
    total_reward_rows = []
    for bout_number, bout in enumerate(selected_bouts):
        total_rewards = 0
        licks = np.asarray(bout["all_licks"], dtype=float)
        for lick, next_lick in zip(licks[:-1], licks[1:]):
            if np.any(np.isclose(lick, bout["rewarded"])):
                total_rewards += 1
            elif not np.any(np.isclose(lick, bout["nonrewarded"])):
                # Invalid current licks are not measured, but rewards already
                # accumulated earlier in the bout are retained.
                continue
            current_position = np.interp(lick, centers, normal_coordinate)
            next_position = np.interp(next_lick, centers, normal_coordinate)
            total_reward_rows.append({
                "bout": bout_number,
                "total_rewards": total_rewards,
                "signed_progress": float(next_position - current_position),
            })
    total_reward_transitions = pd.DataFrame(total_reward_rows)

    # Outcome-independent reference: progress for every classified transition
    # as a function of the current lick's zero-based position in the bout.
    total_lick_rows = []
    for bout_number, bout in enumerate(selected_bouts):
        licks = np.asarray(bout["all_licks"], dtype=float)
        for lick_index, (lick, next_lick) in enumerate(zip(licks[:-1], licks[1:])):
            is_rewarded = np.any(np.isclose(lick, bout["rewarded"]))
            is_nonrewarded = np.any(np.isclose(lick, bout["nonrewarded"]))
            if not (is_rewarded or is_nonrewarded):
                continue
            current_position = np.interp(lick, centers, normal_coordinate)
            next_position = np.interp(next_lick, centers, normal_coordinate)
            total_lick_rows.append({
                "bout": bout_number,
                "licks_since_start": lick_index,
                "signed_progress": float(next_position - current_position),
            })
    total_lick_transitions = pd.DataFrame(total_lick_rows)

    movements = {"Rewarded": [], "Non-rewarded": []}
    visual_movements = {"Rewarded": [], "Non-rewarded": []}
    for bout in selected_bouts:
        licks = np.asarray(bout["all_licks"], dtype=float)
        for lick, next_lick in zip(licks[:-1], licks[1:]):
            if np.any(np.isclose(lick, bout["rewarded"])):
                group = "Rewarded"
            elif np.any(np.isclose(lick, bout["nonrewarded"])):
                group = "Non-rewarded"
            else:
                continue
            d0 = np.interp(lick, centers, distance)
            d1 = np.interp(next_lick, centers, distance)
            movements[group].append(d0 - d1)
            v0 = np.interp(lick, centers, visual_coordinate)
            v1 = np.interp(next_lick, centers, visual_coordinate)
            visual_movements[group].append(v1 - v0)

    movements = {key: np.asarray(value) for key, value in movements.items()}
    visual_movements = {key: np.asarray(value) for key, value in visual_movements.items()}
    rng = np.random.default_rng(42)
    rows = []
    for group, values in movements.items():
        low, high = bootstrap_mean_ci(values, rng, n_bootstraps)
        rows.append({"event": group, "n": len(values), "mean": values.mean(),
                     "ci95_low": low, "ci95_high": high})
    return (movements, visual_movements, svm_view, distance_traces, lick_accumulation,
            consecutive_failure_transitions, total_reward_transitions,
            total_lick_transitions,
            pd.DataFrame(rows), len(units), svm.score(X, y))


def plot_m2_svm_2d(svm_view, n_units, svm_accuracy, n_trajectories=3):
    """Plot M2 lick states and trajectories orthogonal to the full-space SVM."""
    green, red, blue = svm_view["green"], svm_view["red"], svm_view["blue"]
    all_points = np.vstack([green, red, blue])
    x0, x1 = np.percentile(all_points[:, 0], [0.5, 99.5])
    y0, y1 = np.percentile(all_points[:, 1], [0.5, 99.5])
    xpad, ypad = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#071015")
    ax.set_facecolor("#071015")
    ax.scatter(red[:, 0], red[:, 1], s=10, color="#ff4a4a", alpha=0.55,
               edgecolors="none", label=f"Non-rewarded ({len(red)})", rasterized=True)
    ax.scatter(green[:, 0], green[:, 1], s=11, color="#3ee26f", alpha=0.60,
               edgecolors="none", label=f"Rewarded ({len(green)})", rasterized=True)
    ax.scatter(blue[:, 0], blue[:, 1], s=20, color="#3b6cff", alpha=0.50,
               edgecolors="none", label=f"Last lick ({len(blue)})", rasterized=True)

    rng = np.random.default_rng(42)
    trajectories = svm_view["trajectories"]
    if trajectories:
        chosen = rng.choice(len(trajectories), size=min(n_trajectories, len(trajectories)), replace=False)
        for k, idx in enumerate(chosen):
            trajectory = trajectories[idx]
            path = trajectory["path"]
            ax.plot(path[:, 0], path[:, 1], color="#d7fff7",
                    linewidth=3, alpha=0.8,
                    label="Bout trajectories" if k == 0 else None, zorder=4)
            if len(trajectory["green"]):
                ax.scatter(
                    trajectory["green"][:, 0], trajectory["green"][:, 1],
                    s=75, color="#16A34A", edgecolor="white", linewidth=1.1,
                    label="Rewarded licks on trajectories" if k == 0 else None,
                    zorder=7,
                )
            if len(trajectory["red"]):
                ax.scatter(
                    trajectory["red"][:, 0], trajectory["red"][:, 1],
                    s=75, color="#DC2626", edgecolor="white", linewidth=1.1,
                    label="Non-rewarded licks on trajectories" if k == 0 else None,
                    zorder=7,
                )

    boundary, margin = svm_view["boundary"], svm_view["margin"]
    ax.axhline(boundary, color="#00f5ff", linewidth=2.8, linestyle="--",
               label="SVM separator", zorder=5)
    ax.axhline(boundary - margin, color="#58f7ff", linewidth=1.1, linestyle=":")
    ax.axhline(boundary + margin, color="#58f7ff", linewidth=1.1, linestyle=":")
    ax.set_xlim(x0 - xpad, x1 + xpad)
    ax.set_ylim(y0 - ypad, y1 + ypad)
    ax.set_xlabel("Axis inside SVM hyperplane", color="#d7e3ea")
    ax.set_ylabel("SVM normal axis", color="#d7e3ea")
    ax.set_title(f"M2 full-space SVM 2D view\n{n_units} units | SVM acc={svm_accuracy:.2f}",
                 color="#edf7fb")
    ax.tick_params(colors="#b8c7cf")
    ax.grid(color="white", alpha=0.08)
    legend = ax.legend(fontsize=9, facecolor="#08141b", edgecolor="#36505b")
    for text in legend.get_texts():
        text.set_color("#d7e3ea")
    plt.tight_layout()
    plt.show()


def plot_svm_1d(svm_view, n_units, svm_accuracy, region_name):
    """Plot class densities along the axis normal to a regional SVM separator."""
    groups = (
        ("Rewarded", svm_view["green"][:, 1], "#16A34A"),
        ("Non-rewarded", svm_view["red"][:, 1], "#DC2626"),
        ("Last lick", svm_view["blue"][:, 1], "#2563EB"),
    )
    all_values = np.concatenate([values for _, values, _ in groups])
    boundary = svm_view["boundary"]
    margin = svm_view["margin"]
    x_low, x_high = np.percentile(all_values, [0.5, 99.5])
    x_low = min(x_low, boundary - margin)
    x_high = max(x_high, boundary + margin)
    padding = 0.12 * max(x_high - x_low, 1e-9)
    x_grid = np.linspace(x_low - padding, x_high + padding, 500)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    for label, values, color in groups:
        density = gaussian_kde(values)(x_grid)
        ax.plot(x_grid, density, color=color, linewidth=2.8,
                label=f"{label} (n={len(values)})")
        ax.fill_between(x_grid, 0, density, color=color, alpha=0.16)

    ax.axvline(boundary, color="#0891B2", linestyle="--", linewidth=2.5,
               label="SVM separator")
    ax.axvline(boundary - margin, color="#22D3EE", linestyle=":",
               linewidth=1.2, alpha=0.8)
    ax.axvline(boundary + margin, color="#22D3EE", linestyle=":",
               linewidth=1.2, alpha=0.8, label="SVM margins")
    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_xlabel("Position perpendicular to SVM separator (standardized population units)")
    ax.set_ylabel("Probability density")
    ax.set_title(f"{region_name} SVM 1D projection\n{n_units} units | SVM acc={svm_accuracy:.2f}")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.show()


def analyze_lick_accumulation(region_results, max_count=10, n_bootstraps=1000):
    """Analyze rewarded/non-rewarded accumulation for M2 and CP."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    rng = np.random.default_rng(42)
    for row, region in enumerate(("M2", "CP")):
      for column, group in enumerate(("Rewarded", "Non-rewarded")):
        ax = axes[row, column]
        color = "#16A34A" if group == "Rewarded" else "#DC2626"
        data = region_results[region]["lick_accumulation"][group].copy()
        data = data[data["cumulative_count"] <= max_count]
        if data.empty:
            raise ValueError(f"No non-final {group} licks available for {region}")

        # Express each bout relative to its first retained red lick.
        first_distance = data.groupby("bout")["distance"].transform("first")
        data["distance_change"] = data["distance"] - first_distance
        grouped = data.groupby("cumulative_count")["distance_change"]
        summary = grouped.agg(["mean", "count", "std"]).reset_index()
        summary = summary[summary["count"] >= 10]
        summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["count"])
        ax.plot(summary["cumulative_count"], summary["mean"], color=color,
                marker="o", linewidth=2.5)
        ax.fill_between(summary["cumulative_count"],
                        summary["mean"] - summary["ci95"],
                        summary["mean"] + summary["ci95"],
                        color=color, alpha=0.2)

        # Within-bout fixed-effect regression:
        # distance ~ cumulative red + total lick index + elapsed time.
        columns = ["distance", "cumulative_count", "lick_index", "elapsed_s"]
        within = data[columns] - data.groupby("bout")[columns].transform("mean")
        X = within[["cumulative_count", "lick_index", "elapsed_s"]].to_numpy(float)
        y = within["distance"].to_numpy(float)
        slope = np.linalg.lstsq(X, y, rcond=None)[0][0]

        bout_ids = data["bout"].unique()
        row_indices = {
            bout_id: np.flatnonzero(data["bout"].to_numpy() == bout_id)
            for bout_id in bout_ids
        }
        boot_slopes = []
        for _ in range(n_bootstraps):
            sampled = rng.choice(bout_ids, size=len(bout_ids), replace=True)
            sampled_rows = np.concatenate([row_indices[bout_id] for bout_id in sampled])
            boot_X = X[sampled_rows]
            boot_y = y[sampled_rows]
            if np.linalg.matrix_rank(boot_X) == boot_X.shape[1]:
                boot_slopes.append(np.linalg.lstsq(boot_X, boot_y, rcond=None)[0][0])
        ci_low, ci_high = np.percentile(boot_slopes, [2.5, 97.5])

        ax.axhline(0, color="black", linestyle="--", linewidth=1.1)
        ax.set_xlim(1, max_count)
        ax.set_xticks(np.arange(1, max_count + 1))
        ax.set_xlabel(f"Cumulative {group.lower()} lick number")
        ax.set_title(f"{region} — {group}\ncontrolled slope={slope:.3f} [{ci_low:.3f}, {ci_high:.3f}]")
        ax.grid(alpha=0.2)
        print(f"{region} cumulative-{group.lower()} controlled slope: {slope:.4f} "
              f"(bout-bootstrap 95% CI {ci_low:.4f}, {ci_high:.4f})")
    axes[0, 0].set_ylabel("Distance change from first same-type lick\n(standardized units)")
    axes[1, 0].set_ylabel("Distance change from first same-type lick\n(standardized units)")
    fig.suptitle("Does accumulating licks approach the SVM separator?\n"
                 "Negative change/slope = closer; first 10 licks; last licks excluded", fontsize=14)
    plt.tight_layout()
    plt.show()


def analyze_m2_failure_residual(region_results, max_count=7):
    """Estimate M2 failure-streak effect after matching the lick position."""
    data = region_results["M2"]["consecutive_failure_transitions"].copy()
    data = data[data["consecutive_failures"] <= max_count]

    # Leave-one-bout-out reference at the exact same lick position. This avoids
    # using a transition to construct its own expected value.
    position_stats = data.groupby("licks_since_start")["signed_progress"].agg(
        total="sum", count="count"
    )
    bout_position_stats = data.groupby(["bout", "licks_since_start"])["signed_progress"].agg(
        bout_total="sum", bout_count="count"
    )
    data = data.join(position_stats, on="licks_since_start")
    data = data.join(bout_position_stats, on=["bout", "licks_since_start"])
    denominator = data["count"] - data["bout_count"]
    valid_reference = denominator > 0
    data = data[valid_reference].copy()
    data["matched_reference"] = (
        data["total"] - data["bout_total"]
    ) / denominator[valid_reference]
    data["failure_specific_progress"] = (
        data["signed_progress"] - data["matched_reference"]
    )

    # One mean per bout and streak: bouts, rather than individual licks, are
    # the independent observations used for the confidence interval.
    bout_means = data.groupby(["bout", "consecutive_failures"]).agg(
        observed=("signed_progress", "mean"),
        reference=("matched_reference", "mean"),
        effect=("failure_specific_progress", "mean"),
    ).reset_index()
    summary = bout_means.groupby("consecutive_failures").agg(
        observed_mean=("observed", "mean"), observed_std=("observed", "std"),
        reference_mean=("reference", "mean"), reference_std=("reference", "std"),
        effect_mean=("effect", "mean"), effect_std=("effect", "std"),
        count=("bout", "nunique"),
    ).reindex(np.arange(max_count + 1))
    for metric in ("observed", "reference", "effect"):
        summary[f"{metric}_ci95"] = (
            1.96 * summary[f"{metric}_std"] / np.sqrt(summary["count"])
        )
    valid = summary["count"].fillna(0) >= 10
    x = summary.index.to_numpy()[valid]

    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(10.5, 9), sharex=True,
        gridspec_kw={"height_ratios": [1.7, 1]}, facecolor="#F8FAFC",
    )
    for ax in (ax_top, ax_bottom):
        ax.set_facecolor("#F8FAFC")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#94A3B8", alpha=0.22)

    for metric, color, label, linestyle in (
        ("observed", "#7C3AED", "Observed after consecutive failures", "-"),
        ("reference", "#64748B", "Expected at the same lick position", "--"),
    ):
        mean = summary.loc[valid, f"{metric}_mean"].to_numpy()
        ci = summary.loc[valid, f"{metric}_ci95"].to_numpy()
        ax_top.plot(x, mean, color=color, linestyle=linestyle, marker="o",
                    markersize=8, markeredgecolor="white", markeredgewidth=1.3,
                    linewidth=3, label=label, zorder=4)
        ax_top.fill_between(x, mean - ci, mean + ci, color=color,
                            alpha=0.15, linewidth=0, zorder=2)
    ax_top.axhline(0, color="#334155", linestyle=":", linewidth=1.1)
    ax_top.set_ylabel("Progress toward last-lick side\n(standardized units)", fontsize=11)
    ax_top.set_title("M2: observed progression versus position-matched expectation",
                     fontsize=15, pad=12)
    ax_top.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")

    effect = summary.loc[valid, "effect_mean"].to_numpy()
    effect_ci = summary.loc[valid, "effect_ci95"].to_numpy()
    bar_colors = np.where(effect >= 0, "#16A34A", "#DC2626")
    ax_bottom.bar(x, effect, color=bar_colors, alpha=0.78, width=0.68,
                  edgecolor="white", linewidth=1.2, zorder=3)
    ax_bottom.errorbar(x, effect, yerr=effect_ci, fmt="none", ecolor="#334155",
                       elinewidth=1.8, capsize=5, zorder=4)
    ax_bottom.axhline(0, color="#334155", linestyle="--", linewidth=1.3)
    for count_x in x:
        ax_bottom.annotate(
            f"{int(summary.loc[count_x, 'count'])} bouts",
            (count_x, summary.loc[count_x, "effect_mean"]),
            xytext=(0, 8 if summary.loc[count_x, "effect_mean"] >= 0 else -13),
            textcoords="offset points", ha="center", fontsize=8, color="#475569",
        )
    ax_bottom.set_xlim(-0.25, max_count + 0.25)
    ax_bottom.set_xticks(np.arange(max_count + 1))
    ax_bottom.set_xlabel("Consecutive failures before the next lick", fontsize=12)
    ax_bottom.set_ylabel("Specific failure effect\n(observed − expected)", fontsize=11)
    ax_bottom.set_title("Green = extra progress attributable to failures; red = less than expected",
                        fontsize=11)
    plt.tight_layout()
    plt.show()
    return data, summary


def analyze_consecutive_failures(region_results, max_count=7):
    """Plot signed lick-to-next-lick progress toward the last-lick SVM side."""
    fig, ax = plt.subplots(figsize=(10.5, 7), facecolor="#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    styles = {"M2": ("#7C3AED", "M2"),
              "CP": ("#F97316", "CP")}

    for region, (color, label) in styles.items():
        data = region_results[region]["consecutive_failure_transitions"].copy()
        data = data[data["consecutive_failures"] <= max_count]
        summary = data.groupby("consecutive_failures")["signed_progress"].agg(
            ["mean", "count", "std"]
        ).reindex(np.arange(max_count + 1))
        summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["count"])
        valid = summary["count"].fillna(0) >= 10
        x = summary.index.to_numpy()[valid]
        mean = summary.loc[valid, "mean"].to_numpy()
        ci = summary.loc[valid, "ci95"].to_numpy()
        ax.plot(x, mean, color=color, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.4,
                linewidth=3.2, label=f"{label} — consecutive failures", zorder=4)
        ax.fill_between(x, mean - ci, mean + ci, color=color,
                        alpha=0.18, linewidth=0, zorder=2)
        for count_x in x:
            count = int(summary.loc[count_x, "count"])
            ax.annotate(f"n={count}", (count_x, summary.loc[count_x, "mean"]),
                        xytext=(0, 10), textcoords="offset points",
                        ha="center", color=color, fontsize=8, alpha=0.85)

        reference = region_results[region]["total_lick_transitions"].copy()
        reference = reference[reference["licks_since_start"] <= max_count]
        reference_summary = reference.groupby("licks_since_start")["signed_progress"].agg(
            ["mean", "count"]
        ).reindex(np.arange(max_count + 1))
        reference_valid = reference_summary["count"].fillna(0) >= 10
        ax.plot(
            reference_summary.index.to_numpy()[reference_valid],
            reference_summary.loc[reference_valid, "mean"].to_numpy(),
            color=color, linestyle="--", linewidth=2.0, alpha=0.65,
            label=f"{label} — lick number reference", zorder=3,
        )

    ax.axhline(0, color="#334155", linestyle="--", linewidth=1.3)
    ax.set_xlim(-0.25, max_count + 0.25)
    ax.set_xticks(np.arange(max_count + 1))
    ax.set_xlabel("Consecutive failures before the next lick", fontsize=12)
    ax.set_ylabel("Signed progress from current to next lick\n"
                  "(standardized population units)", fontsize=12)
    ax.set_title("Progress toward the last-lick side by consecutive-failure streak\n"
                 "Dashed curves = reference by lick number since bout start",
                 fontsize=15, pad=14)
    ax.grid(axis="y", color="#94A3B8", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10)
    plt.tight_layout()
    plt.show()


def analyze_total_rewards(region_results, max_count=7):
    """Plot signed lick-to-next-lick progress by total rewards in the bout."""
    fig, ax = plt.subplots(figsize=(10.5, 7), facecolor="#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    styles = {"M2": ("#7C3AED", "M2"), "CP": ("#F97316", "CP")}

    for region, (color, label) in styles.items():
        data = region_results[region]["total_reward_transitions"].copy()
        data = data[data["total_rewards"] <= max_count]
        summary = data.groupby("total_rewards")["signed_progress"].agg(
            ["mean", "count", "std"]
        ).reindex(np.arange(max_count + 1))
        summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["count"])
        valid = summary["count"].fillna(0) >= 10
        x = summary.index.to_numpy()[valid]
        mean = summary.loc[valid, "mean"].to_numpy()
        ci = summary.loc[valid, "ci95"].to_numpy()
        ax.plot(x, mean, color=color, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.4,
                linewidth=3.2, label=label, zorder=4)
        ax.fill_between(x, mean - ci, mean + ci, color=color,
                        alpha=0.18, linewidth=0, zorder=2)
        for count_x in x:
            ax.annotate(f"n={int(summary.loc[count_x, 'count'])}",
                        (count_x, summary.loc[count_x, "mean"]),
                        xytext=(0, 10), textcoords="offset points",
                        ha="center", color=color, fontsize=8, alpha=0.85)

    ax.axhline(0, color="#334155", linestyle="--", linewidth=1.3)
    ax.set_xlim(-0.25, max_count + 0.25)
    ax.set_xticks(np.arange(max_count + 1))
    ax.set_xlabel("Total rewarded licks since bout start", fontsize=12)
    ax.set_ylabel("Signed progress from current to next lick\n"
                  "(standardized population units)", fontsize=12)
    ax.set_title("Progress toward the last-lick side by accumulated rewards\n"
                 "Positive = toward blue last-lick state | negative = opposite direction",
                 fontsize=15, pad=14)
    ax.grid(axis="y", color="#94A3B8", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10)
    plt.tight_layout()
    plt.show()


def analyze_red_m2_vs_rest(region_results, max_count=7, n_bootstraps=1000):
    """Overlay non-rewarded accumulation for M2 and all QC units outside M2."""
    fig, ax = plt.subplots(figsize=(10.5, 7), facecolor="#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    rng = np.random.default_rng(42)
    styles = {"M2": ("#7C3AED", "M2"),
              "Rest": ("#F97316", "All QC units outside M2")}

    for region, (color, region_label) in styles.items():
        data = region_results[region]["lick_accumulation"]["Non-rewarded"].copy()
        data = data[data["cumulative_count"] <= max_count]
        if data.empty:
            raise ValueError(f"No non-final non-rewarded licks for {region}")
        first_distance = data.groupby("bout")["distance"].transform("first")
        data["distance_change"] = data["distance"] - first_distance
        summary = data.groupby("cumulative_count")["distance_change"].agg(
            ["mean", "count", "std"]
        ).reset_index()
        summary = summary[summary["count"] >= 10]
        summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["count"])

        columns = ["distance", "cumulative_count", "lick_index", "elapsed_s"]
        within = data[columns] - data.groupby("bout")[columns].transform("mean")
        X = within[["cumulative_count", "lick_index", "elapsed_s"]].to_numpy(float)
        y = within["distance"].to_numpy(float)
        slope = np.linalg.lstsq(X, y, rcond=None)[0][0]
        bout_ids = data["bout"].unique()
        row_indices = {bout_id: np.flatnonzero(data["bout"].to_numpy() == bout_id)
                       for bout_id in bout_ids}
        boot_slopes = []
        for _ in range(n_bootstraps):
            sampled = rng.choice(bout_ids, size=len(bout_ids), replace=True)
            sampled_rows = np.concatenate([row_indices[bout_id] for bout_id in sampled])
            boot_X, boot_y = X[sampled_rows], y[sampled_rows]
            if np.linalg.matrix_rank(boot_X) == boot_X.shape[1]:
                boot_slopes.append(np.linalg.lstsq(boot_X, boot_y, rcond=None)[0][0])
        ci_low, ci_high = np.percentile(boot_slopes, [2.5, 97.5])

        label = (f"{region_label}  |  slope={slope:.3f} "
                 f"[{ci_low:.3f}, {ci_high:.3f}]")
        ax.plot(summary["cumulative_count"], summary["mean"], color=color,
                marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=1.4, linewidth=3.2, label=label, zorder=4)
        ax.fill_between(summary["cumulative_count"],
                        summary["mean"] - summary["ci95"],
                        summary["mean"] + summary["ci95"],
                        color=color, alpha=0.18, linewidth=0, zorder=2)
        print(f"{region} cumulative non-rewarded controlled slope: {slope:.4f} "
              f"(bout-bootstrap 95% CI {ci_low:.4f}, {ci_high:.4f})")

    ax.axhline(0, color="#334155", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.set_xlim(0.8, max_count + 0.2)
    ax.set_xticks(np.arange(1, max_count + 1))
    ax.set_xlabel("Cumulative non-rewarded lick number in bout", fontsize=12)
    ax.set_ylabel("Distance change from first non-rewarded lick\n"
                  "(standardized population units)", fontsize=12)
    ax.set_title("Approach to the regional SVM separator as non-rewarded licks accumulate\n"
                 "Negative values = closer | last licks excluded", fontsize=15, pad=14)
    ax.grid(axis="y", color="#94A3B8", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_regional_distance_curves(region_results):
    """Plot lick-aligned distance to each regional SVM separator."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)
    styles = {"Rewarded": "#16A34A", "Non-rewarded": "#DC2626"}
    for ax, region in zip(axes, ("M2", "CP")):
        traces = region_results[region]["distance_traces"]
        relative_time = traces["time"]
        for group, color in styles.items():
            values = traces[group]
            if len(values) == 0:
                continue
            mean = values.mean(axis=0)
            sem = values.std(axis=0, ddof=1) / np.sqrt(len(values))
            ci = 1.96 * sem
            ax.plot(relative_time, mean, color=color, linewidth=2.6,
                    label=f"{group} (n={len(values)})")
            ax.fill_between(relative_time, mean - ci, mean + ci,
                            color=color, alpha=0.18, linewidth=0)
        ax.axvline(0, color="black", linestyle="--", linewidth=1.2,
                   label="Lick")
        ax.axhline(0, color="#64748B", linestyle=":", linewidth=1.3,
                   label="Pre-lick baseline")
        ax.set_title(f"{region} distance to SVM separator")
        ax.set_xlabel("Time from lick (s)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Distance change from pre-lick baseline (%)")
    fig.suptitle("Lick-aligned distance change (negative = toward separator; mean ± 95% CI)", fontsize=14)
    plt.tight_layout()
    plt.show()


def extract_y_from_locations(locations, name="locations"):
    if isinstance(locations, dict):
        if "y" in locations:
            return np.asarray(locations["y"], dtype=float).reshape(-1)

        for key in ["sampled_locations_um", "unit_locations", "locations"]:
            if key in locations:
                arr = np.asarray(locations[key])

                if arr.dtype.names is not None:
                    if "y" in arr.dtype.names:
                        return np.asarray(arr["y"], dtype=float).reshape(-1)
                    raise ValueError(f"{name}: structured array has no 'y' field. Fields: {arr.dtype.names}")

                if arr.ndim == 2 and arr.shape[1] >= 2:
                    return np.asarray(arr[:, 1], dtype=float).reshape(-1)

                if arr.ndim == 1:
                    return np.asarray(arr, dtype=float).reshape(-1)

                raise ValueError(f"{name}: unsupported array shape in key '{key}': {arr.shape}")

        raise ValueError(f"{name}: unknown dict keys: {list(locations.keys())}")

    arr = np.asarray(locations)

    if arr.dtype.names is not None:
        if "y" in arr.dtype.names:
            return np.asarray(arr["y"], dtype=float).reshape(-1)
        raise ValueError(f"{name}: structured array has no 'y' field. Fields: {arr.dtype.names}")

    if arr.ndim == 2 and arr.shape[1] >= 2:
        return np.asarray(arr[:, 1], dtype=float).reshape(-1)

    if arr.ndim == 1:
        return np.asarray(arr, dtype=float).reshape(-1)

    raise ValueError(f"{name}: unsupported shape {arr.shape}")


def gaussian_kernel1d(sigma, radius=None):
    if sigma <= 0:
        return np.array([1.0], dtype=float)
    if radius is None:
        radius = max(1, int(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    return k


def gaussian_smooth_1d(arr, sigma, axis):
    if sigma <= 0:
        return arr
    kernel = gaussian_kernel1d(sigma)
    return np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=axis, arr=arr)


def gaussian_smooth_reflect_1d(arr, sigma):
    if sigma <= 0:
        return arr.copy()
    kernel = gaussian_kernel1d(sigma)
    pad = len(kernel) // 2
    padded = np.pad(arr, pad_width=pad, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def zscore_from_baseline(curve, time_centers, baseline_start, baseline_end):
    baseline_mask = (time_centers >= baseline_start) & (time_centers < baseline_end)
    if baseline_mask.sum() == 0:
        return np.full_like(curve, np.nan, dtype=float)
    baseline = curve[baseline_mask]
    mu = np.mean(baseline)
    sigma = np.std(baseline)
    if sigma < 1e-12:
        return curve - mu
    return (curve - mu) / sigma


def zscore_from_baseline_mask(curve, baseline_mask):
    baseline = curve[baseline_mask]
    mu = np.mean(baseline)
    sigma = np.std(baseline)
    if sigma < 1e-12:
        return curve - mu
    return (curve - mu) / sigma


def histogram_rate(times, bins):
    counts, _ = np.histogram(times, bins=bins)
    bin_width = np.diff(bins)[0]
    return counts / bin_width


def build_profiles_for_band(
    spike_times_beh_band,
    valid_bout_starts,
    valid_first_licks,
    valid_last_licks,
    pre_window_s,
    post_window_s,
    time_bin_s,
    n_bins_start_to_first,
    n_bins_first_to_last,
):
    pre_bins = np.arange(-pre_window_s, 0 + time_bin_s, time_bin_s)
    post_bins = np.arange(0, post_window_s + time_bin_s, time_bin_s)

    n_pre = len(pre_bins) - 1
    n_mid1 = n_bins_start_to_first
    n_mid2 = n_bins_first_to_last
    n_post = len(post_bins) - 1

    baseline_mask = np.r_[
        np.ones(n_pre, dtype=bool),
        np.zeros(n_mid1 + n_mid2 + n_post, dtype=bool)
    ]

    all_profiles_z = []

    for bout_start, first_lick, last_lick in zip(valid_bout_starts, valid_first_licks, valid_last_licks):
        pre_start = bout_start - pre_window_s
        pre_stop = bout_start
        pre_mask = (spike_times_beh_band >= pre_start) & (spike_times_beh_band < pre_stop)
        pre_times = spike_times_beh_band[pre_mask] - bout_start
        pre_rate = histogram_rate(pre_times, pre_bins)

        mid1_duration = first_lick - bout_start
        if mid1_duration <= 0:
            continue

        mid1_mask = (spike_times_beh_band >= bout_start) & (spike_times_beh_band < first_lick)
        mid1_times_norm = (spike_times_beh_band[mid1_mask] - bout_start) / mid1_duration
        mid1_bins = np.linspace(0, 1, n_mid1 + 1)
        mid1_rate = np.histogram(mid1_times_norm, bins=mid1_bins)[0] / (mid1_duration / n_mid1)

        mid2_duration = last_lick - first_lick
        if mid2_duration <= 0:
            continue

        mid2_mask = (spike_times_beh_band >= first_lick) & (spike_times_beh_band < last_lick)
        mid2_times_norm = (spike_times_beh_band[mid2_mask] - first_lick) / mid2_duration
        mid2_bins = np.linspace(0, 1, n_mid2 + 1)
        mid2_rate = np.histogram(mid2_times_norm, bins=mid2_bins)[0] / (mid2_duration / n_mid2)

        post_start = last_lick
        post_stop = last_lick + post_window_s
        post_mask = (spike_times_beh_band >= post_start) & (spike_times_beh_band < post_stop)
        post_times = spike_times_beh_band[post_mask] - last_lick
        post_rate = histogram_rate(post_times, post_bins)

        profile = np.concatenate([pre_rate, mid1_rate, mid2_rate, post_rate])
        profile_z = zscore_from_baseline_mask(profile, baseline_mask)
        all_profiles_z.append(profile_z)

    if len(all_profiles_z) == 0:
        raise ValueError("No bout profiles could be built for this depth band.")

    all_profiles_z = np.vstack(all_profiles_z)
    return (
        all_profiles_z,
        np.mean(all_profiles_z, axis=0),
        np.std(all_profiles_z, axis=0),
    )


def hex_to_rgb01(hex_color):
    hex_color = hex_color.lstrip("#")
    return np.array([
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16)
    ], dtype=float) / 255.0


def smooth_positive(x, sigma):
    y = gaussian_smooth_1d(x, sigma=sigma, axis=0)
    return np.maximum(y, 0)


# ==========================================================
# === PLOTTING FUNCTIONS ==================================
# ==========================================================

def plot_heatmap_probe(
    heatmap,
    time_bins,
    depth_bins,
    spike_density_smooth,
    depth_centers,
    region_segments=None,
    bout_times=None,
    bout_color="#4FC3F7",
    title="Spike activity along probe",
):
    """Plot spike activity with optional bout markers and histology labels."""
    vmin = np.percentile(heatmap, 10)
    vmax = np.percentile(heatmap, 99)

    if vmax <= vmin:
        vmax = vmin + 1e-3

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(13, 9),
        gridspec_kw={"width_ratios": [4, 1]},
        sharey=True
    )

    im = ax0.imshow(
        heatmap,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=[time_bins[0], time_bins[-1], depth_bins[0], depth_bins[-1]],
        cmap="magma",
        vmin=vmin,
        vmax=vmax
    )

    if bout_times is not None:
        for t in bout_times:
            ax0.axvline(t, color=bout_color, linewidth=0.9, alpha=0.85)

    ax0.set_title(title)
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Depth (µm)")

    cbar = plt.colorbar(im, ax=ax0)
    cbar.set_label("Spike rate")

    ax1.plot(spike_density_smooth, depth_centers, linewidth=2, color="black")
    ax1.fill_betweenx(depth_centers, 0, spike_density_smooth, alpha=0.3, color="gray")
    ax1.set_title("Spike density")
    ax1.set_xlabel("Spike count")
    ax1.grid(alpha=0.3)

    if region_segments:
        y_min, y_max = depth_bins[0], depth_bins[-1]
        for segment in region_segments:
            start = max(float(segment["start_um"]), y_min)
            end = min(float(segment["end_um"]), y_max)
            if end <= start:
                continue

            for ax in (ax0, ax1):
                ax.axhline(start, color="white", linewidth=0.6, alpha=0.55)

            ax1.text(
                1.04,
                0.5 * (start + end),
                str(segment["region"]),
                transform=ax1.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=7,
                clip_on=False,
            )

    plt.tight_layout(rect=(0, 0, 0.94, 1))
    plt.show()


def plot_random_bouts_depth_bands(
    spike_times_beh_filtered, spike_depths_filtered, bout_starts, lick_rewarded, lick_nonrewarded,
    valid_bout_starts, DEPTH_BAND_1, DEPTH_BAND_2, DEPTH_BAND_3,
    BAND_NAME_1, BAND_NAME_2, BAND_NAME_3,
    COLOR_BAND_1, COLOR_BAND_2, COLOR_BAND_3,
    REWARDED_COLOR, NONREWARDED_COLOR,
    N_BOUTS_TO_PLOT, RANDOM_SEED,
    RAMBOUTS_T_BEFORE, RAMBOUTS_T_AFTER, RAMBOUTS_TIME_BIN_S, RAMBOUTS_SMOOTH_SIGMA_CURVE
):
    """Plot random valid bouts with activity by depth bands"""
    # Select random valid bouts
    if len(valid_bout_starts) == 0:
        raise ValueError("No valid bouts found.")

    rng = np.random.default_rng(RANDOM_SEED)
    n_keep = min(N_BOUTS_TO_PLOT, len(valid_bout_starts))
    selected_bouts = np.sort(rng.choice(valid_bout_starts, size=n_keep, replace=False))

    # Compute global z-score stats per depth band
    global_t_start = np.floor(np.min(spike_times_beh_filtered))
    global_t_stop = np.ceil(np.max(spike_times_beh_filtered)) + RAMBOUTS_TIME_BIN_S
    global_time_bins = np.arange(global_t_start, global_t_stop + RAMBOUTS_TIME_BIN_S, RAMBOUTS_TIME_BIN_S)

    mask_band1 = (spike_depths_filtered >= DEPTH_BAND_1[0]) & (spike_depths_filtered < DEPTH_BAND_1[1])
    mask_band2 = (spike_depths_filtered >= DEPTH_BAND_2[0]) & (spike_depths_filtered < DEPTH_BAND_2[1])
    mask_band3 = spike_depths_filtered >= DEPTH_BAND_3[0]

    global_counts1, _ = np.histogram(spike_times_beh_filtered[mask_band1], bins=global_time_bins)
    global_counts2, _ = np.histogram(spike_times_beh_filtered[mask_band2], bins=global_time_bins)
    global_counts3, _ = np.histogram(spike_times_beh_filtered[mask_band3], bins=global_time_bins)

    global_rate1 = global_counts1 / RAMBOUTS_TIME_BIN_S
    global_rate2 = global_counts2 / RAMBOUTS_TIME_BIN_S
    global_rate3 = global_counts3 / RAMBOUTS_TIME_BIN_S

    mu1, sigma1 = np.mean(global_rate1), np.std(global_rate1)
    mu2, sigma2 = np.mean(global_rate2), np.std(global_rate2)
    mu3, sigma3 = np.mean(global_rate3), np.std(global_rate3)

    sigma1 = max(sigma1, 1e-12)
    sigma2 = max(sigma2, 1e-12)
    sigma3 = max(sigma3, 1e-12)

    print("Global z-score stats (depth bands):")
    print(f"  {BAND_NAME_1}: mu={mu1:.3f}, sigma={sigma1:.3f}")
    print(f"  {BAND_NAME_2}: mu={mu2:.3f}, sigma={sigma2:.3f}")
    print(f"  {BAND_NAME_3}: mu={mu3:.3f}, sigma={sigma3:.3f}")

    # Plot
    ncols = 1
    nrows = len(selected_bouts)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.2 * nrows), sharex=False, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for i, bout_t in enumerate(selected_bouts):
        ax = axes[i]
        bout_idx = np.where(bout_starts == bout_t)[0]
        
        if len(bout_idx) == 0:
            ax.set_title(f"Bout {i+1} | impossible to find index")
            ax.grid(alpha=0.3)
            continue

        bout_idx = bout_idx[0]
        bout_start = bout_starts[bout_idx]
        bout_stop = bout_starts[bout_idx + 1] if bout_idx < len(bout_starts) - 1 else np.inf

        bout_rewarded = lick_rewarded[(lick_rewarded >= bout_start) & (lick_rewarded < bout_stop)]
        bout_nonrewarded = lick_nonrewarded[(lick_nonrewarded >= bout_start) & (lick_nonrewarded < bout_stop)]
        bout_licks = np.sort(np.concatenate([bout_rewarded, bout_nonrewarded]))

        if len(bout_licks) == 0:
            ax.set_title(f"Bout {i+1} | no licks")
            ax.grid(alpha=0.3)
            continue

        first_lick = bout_licks[0]
        last_lick = bout_licks[-1]

        win_start = first_lick - RAMBOUTS_T_BEFORE
        win_stop = last_lick + RAMBOUTS_T_AFTER

        rel_time_bins = np.arange(-RAMBOUTS_T_BEFORE, (last_lick - first_lick) + RAMBOUTS_T_AFTER + RAMBOUTS_TIME_BIN_S, RAMBOUTS_TIME_BIN_S)
        time_centers = 0.5 * (rel_time_bins[:-1] + rel_time_bins[1:])

        spike_mask = (spike_times_beh_filtered >= win_start) & (spike_times_beh_filtered <= win_stop)
        local_spike_times = spike_times_beh_filtered[spike_mask] - first_lick
        local_spike_depths = spike_depths_filtered[spike_mask]

        local_mask_band1 = (local_spike_depths >= DEPTH_BAND_1[0]) & (local_spike_depths < DEPTH_BAND_1[1])
        local_mask_band2 = (local_spike_depths >= DEPTH_BAND_2[0]) & (local_spike_depths < DEPTH_BAND_2[1])
        local_mask_band3 = local_spike_depths >= DEPTH_BAND_3[0]

        counts1, _ = np.histogram(local_spike_times[local_mask_band1], bins=rel_time_bins)
        counts2, _ = np.histogram(local_spike_times[local_mask_band2], bins=rel_time_bins)
        counts3, _ = np.histogram(local_spike_times[local_mask_band3], bins=rel_time_bins)

        rate1 = counts1 / RAMBOUTS_TIME_BIN_S
        rate2 = counts2 / RAMBOUTS_TIME_BIN_S
        rate3 = counts3 / RAMBOUTS_TIME_BIN_S

        rate1_z = (rate1 - mu1) / sigma1
        rate2_z = (rate2 - mu2) / sigma2
        rate3_z = (rate3 - mu3) / sigma3

        rate1_s = gaussian_smooth_1d(rate1_z, RAMBOUTS_SMOOTH_SIGMA_CURVE, axis=0)
        rate2_s = gaussian_smooth_1d(rate2_z, RAMBOUTS_SMOOTH_SIGMA_CURVE, axis=0)
        rate3_s = gaussian_smooth_1d(rate3_z, RAMBOUTS_SMOOTH_SIGMA_CURVE, axis=0)

        local_rewarded = lick_rewarded[(lick_rewarded >= win_start) & (lick_rewarded <= win_stop)] - first_lick
        local_nonrewarded = lick_nonrewarded[(lick_nonrewarded >= win_start) & (lick_nonrewarded <= win_stop)] - first_lick

        ax.plot(time_centers, rate1_s, color=COLOR_BAND_1, linewidth=2.0)
        ax.plot(time_centers, rate2_s, color=COLOR_BAND_2, linewidth=2.0)
        ax.plot(time_centers, rate3_s, color=COLOR_BAND_3, linewidth=2.2)

        for t in local_rewarded:
            ax.axvline(t, color=REWARDED_COLOR, linewidth=1.2, alpha=0.30)
        for t in local_nonrewarded:
            ax.axvline(t, color=NONREWARDED_COLOR, linewidth=1.2, alpha=0.30)

        ax.set_title(f"Bout {i+1} | 1st lick = {first_lick:.2f}s | last lick = {last_lick:.2f}s", fontsize=12)
        ax.grid(alpha=0.3)

    for ax in axes:
        ax.set_ylabel("Spike density\n(global z-score)")

    axes[-1].set_xlabel("Time from first lick of bout (s)")

    handles = [
        plt.Line2D([0], [0], color=COLOR_BAND_1, lw=2.0, label=BAND_NAME_1),
        plt.Line2D([0], [0], color=COLOR_BAND_2, lw=2.0, label=BAND_NAME_2),
        plt.Line2D([0], [0], color=COLOR_BAND_3, lw=2.2, label=BAND_NAME_3),
        plt.Line2D([0], [0], color=REWARDED_COLOR, lw=2.0, label="Rewarded licks"),
        plt.Line2D([0], [0], color=NONREWARDED_COLOR, lw=2.0, label="Non-rewarded licks"),
    ]

    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=5, frameon=False, fontsize=10.5)
    plt.suptitle("Spike density by depth band", y=1.02, fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()


def plot_random_bouts_rgb_mixing(
    spike_times_beh_filtered, spike_depths_filtered, bout_starts, lick_rewarded, lick_nonrewarded,
    valid_bout_starts, DEPTH_BAND_1, DEPTH_BAND_2, DEPTH_BAND_3,
    BAND_NAME_1, BAND_NAME_2, BAND_NAME_3,
    COLOR_BAND_1, COLOR_BAND_2, COLOR_BAND_3,
    REWARDED_COLOR, NONREWARDED_COLOR, BOUT_COLOR, GLOBAL_CURVE_COLOR,
    N_BOUTS_TO_PLOT, RANDOM_SEED,
    RGBMIX_T_BEFORE, RGBMIX_T_AFTER, RGBMIX_TIME_BIN_S, RGBMIX_SMOOTH_SIGMA_CURVE
):
    """Plot random valid bouts with RGB mixing of depth bands"""
    # Select random valid bouts
    rng = np.random.default_rng(RANDOM_SEED)
    n_keep = min(N_BOUTS_TO_PLOT, len(valid_bout_starts))
    selected_bouts = np.sort(rng.choice(valid_bout_starts, size=n_keep, replace=False))

    # Compute global z-score stats for RGB mixing
    global_t_start = np.floor(np.min(spike_times_beh_filtered))
    global_t_stop = np.ceil(np.max(spike_times_beh_filtered)) + RGBMIX_TIME_BIN_S
    global_time_bins = np.arange(global_t_start, global_t_stop + RGBMIX_TIME_BIN_S, RGBMIX_TIME_BIN_S)

    mask_band1 = (spike_depths_filtered >= DEPTH_BAND_1[0]) & (spike_depths_filtered < DEPTH_BAND_1[1])
    mask_band2 = (spike_depths_filtered >= DEPTH_BAND_2[0]) & (spike_depths_filtered < DEPTH_BAND_2[1])
    mask_band3 = spike_depths_filtered >= DEPTH_BAND_3[0]

    global_counts1, _ = np.histogram(spike_times_beh_filtered[mask_band1], bins=global_time_bins)
    global_counts2, _ = np.histogram(spike_times_beh_filtered[mask_band2], bins=global_time_bins)
    global_counts3, _ = np.histogram(spike_times_beh_filtered[mask_band3], bins=global_time_bins)

    global_rate1 = global_counts1 / RGBMIX_TIME_BIN_S
    global_rate2 = global_counts2 / RGBMIX_TIME_BIN_S
    global_rate3 = global_counts3 / RGBMIX_TIME_BIN_S

    mu1, sigma1 = np.mean(global_rate1), np.std(global_rate1)
    mu2, sigma2 = np.mean(global_rate2), np.std(global_rate2)
    mu3, sigma3 = np.mean(global_rate3), np.std(global_rate3)

    sigma1 = max(sigma1, 1e-12)
    sigma2 = max(sigma2, 1e-12)
    sigma3 = max(sigma3, 1e-12)

    c1 = hex_to_rgb01(COLOR_BAND_1)
    c2 = hex_to_rgb01(COLOR_BAND_2)
    c3 = hex_to_rgb01(COLOR_BAND_3)

    print("Global z-score stats (RGB mixing):")
    print(f"  {BAND_NAME_1}: mu={mu1:.3f}, sigma={sigma1:.3f}")
    print(f"  {BAND_NAME_2}: mu={mu2:.3f}, sigma={sigma2:.3f}")
    print(f"  {BAND_NAME_3}: mu={mu3:.3f}, sigma={sigma3:.3f}")

    # Plot
    ncols = 1
    nrows = len(selected_bouts)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.4 * nrows), sharex=False, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for i, bout_t in enumerate(selected_bouts):
        ax = axes[i]

        win_start = bout_t - RGBMIX_T_BEFORE
        win_stop = bout_t + RGBMIX_T_AFTER

        rel_time_bins = np.arange(-RGBMIX_T_BEFORE, RGBMIX_T_AFTER + RGBMIX_TIME_BIN_S, RGBMIX_TIME_BIN_S)
        time_centers = 0.5 * (rel_time_bins[:-1] + rel_time_bins[1:])

        spike_mask = (spike_times_beh_filtered >= win_start) & (spike_times_beh_filtered <= win_stop)
        local_spike_times = spike_times_beh_filtered[spike_mask] - bout_t
        local_spike_depths = spike_depths_filtered[spike_mask]

        local_mask_band1 = (local_spike_depths >= DEPTH_BAND_1[0]) & (local_spike_depths < DEPTH_BAND_1[1])
        local_mask_band2 = (local_spike_depths >= DEPTH_BAND_2[0]) & (local_spike_depths < DEPTH_BAND_2[1])
        local_mask_band3 = local_spike_depths >= DEPTH_BAND_3[0]

        counts1, _ = np.histogram(local_spike_times[local_mask_band1], bins=rel_time_bins)
        counts2, _ = np.histogram(local_spike_times[local_mask_band2], bins=rel_time_bins)
        counts3, _ = np.histogram(local_spike_times[local_mask_band3], bins=rel_time_bins)

        rate1 = counts1 / RGBMIX_TIME_BIN_S
        rate2 = counts2 / RGBMIX_TIME_BIN_S
        rate3 = counts3 / RGBMIX_TIME_BIN_S

        rate1_z = (rate1 - mu1) / sigma1
        rate2_z = (rate2 - mu2) / sigma2
        rate3_z = (rate3 - mu3) / sigma3

        rate1_s = gaussian_smooth_1d(rate1_z, RGBMIX_SMOOTH_SIGMA_CURVE, axis=0)
        rate2_s = gaussian_smooth_1d(rate2_z, RGBMIX_SMOOTH_SIGMA_CURVE, axis=0)
        rate3_s = gaussian_smooth_1d(rate3_z, RGBMIX_SMOOTH_SIGMA_CURVE, axis=0)

        global_curve = (rate1_s + rate2_s + rate3_s) / 3.0

        p1 = smooth_positive(rate1_s, sigma=0.8)
        p2 = smooth_positive(rate2_s, sigma=0.8)
        p3 = smooth_positive(rate3_s, sigma=0.8)

        weight_sum = p1 + p2 + p3
        valid_color_mask = weight_sum > 1e-12

        w1 = np.zeros_like(weight_sum)
        w2 = np.zeros_like(weight_sum)
        w3 = np.zeros_like(weight_sum)

        w1[valid_color_mask] = p1[valid_color_mask] / weight_sum[valid_color_mask]
        w2[valid_color_mask] = p2[valid_color_mask] / weight_sum[valid_color_mask]
        w3[valid_color_mask] = p3[valid_color_mask] / weight_sum[valid_color_mask]

        rgb = np.zeros((len(time_centers), 3), dtype=float)
        rgb[:] = 0.85
        rgb[valid_color_mask] = (
            w1[valid_color_mask, None] * c1
            + w2[valid_color_mask, None] * c2
            + w3[valid_color_mask, None] * c3
        )

        rgb = 0.15 + 0.85 * rgb
        rgb = np.clip(rgb, 0, 1)

        local_rewarded = lick_rewarded[(lick_rewarded >= win_start) & (lick_rewarded <= win_stop)] - bout_t
        local_nonrewarded = lick_nonrewarded[(lick_nonrewarded >= win_start) & (lick_nonrewarded <= win_stop)] - bout_t

        for j in range(len(time_centers)):
            ax.fill_between(
                [rel_time_bins[j], rel_time_bins[j + 1]],
                [0, 0],
                [global_curve[j], global_curve[j]],
                color=rgb[j],
                alpha=0.65,
                linewidth=0
            )

        ax.plot(time_centers, global_curve, color=GLOBAL_CURVE_COLOR, linewidth=2.6, zorder=3)
        ax.axvline(0, color=BOUT_COLOR, linewidth=2.2, alpha=0.95)

        for t in local_rewarded:
            ax.axvline(t, color=REWARDED_COLOR, linewidth=1.1, alpha=0.22)
        for t in local_nonrewarded:
            ax.axvline(t, color=NONREWARDED_COLOR, linewidth=1.1, alpha=0.22)

        ax.axhline(0, color="black", linewidth=0.8, alpha=0.45)
        ax.set_title(f"Bout {i+1} | center = {bout_t:.2f}s", fontsize=12)
        ax.grid(alpha=0.25)

    for ax in axes:
        ax.set_ylabel("Global activity\n(global z-score)")

    axes[-1].set_xlabel("Time from bout start (s)")

    handles = [
        plt.Line2D([0], [0], color=GLOBAL_CURVE_COLOR, lw=2.6, label="Global activity"),
        plt.Line2D([0], [0], color=COLOR_BAND_1, lw=6, alpha=0.7, label=BAND_NAME_1),
        plt.Line2D([0], [0], color=COLOR_BAND_2, lw=6, alpha=0.7, label=BAND_NAME_2),
        plt.Line2D([0], [0], color=COLOR_BAND_3, lw=6, alpha=0.7, label=BAND_NAME_3),
        plt.Line2D([0], [0], color=BOUT_COLOR, lw=2.0, label="Bout start"),
        plt.Line2D([0], [0], color=REWARDED_COLOR, lw=2.0, label="Rewarded licks"),
        plt.Line2D([0], [0], color=NONREWARDED_COLOR, lw=2.0, label="Non-rewarded licks"),
    ]

    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=7, frameon=False, fontsize=10.5)
    plt.suptitle("Global spike activity with RGB depth mixing", y=1.02, fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()


def plot_warped_profiles(
    spike_times_beh_filtered, spike_depths_filtered,
    valid_bout_starts, valid_first_licks, valid_last_licks,
    DEPTH_BAND_1, DEPTH_BAND_2, DEPTH_BAND_3,
    BAND_NAME_1, BAND_NAME_2, BAND_NAME_3,
    COLOR_BAND_1, COLOR_BAND_2, COLOR_BAND_3, STD_COLOR_BAND_3,
    START_COLOR, FIRSTLICK_COLOR, ENDLICK_COLOR,
    BG_PRE, BG_MID1, BG_MID2, BG_POST,
    WARPED_PRE_WINDOW_S, WARPED_POST_WINDOW_S, WARPED_TIME_BIN_S,
    WARPED_SMOOTH_SIGMA, WARPED_N_BINS_START_TO_FIRST, WARPED_N_BINS_FIRST_TO_LAST
):
    """Plot warped profiles by depth band"""
    # Split spikes by depth band
    mask_band1 = (spike_depths_filtered >= DEPTH_BAND_1[0]) & (spike_depths_filtered < DEPTH_BAND_1[1])
    mask_band2 = (spike_depths_filtered >= DEPTH_BAND_2[0]) & (spike_depths_filtered < DEPTH_BAND_2[1])
    mask_band3 = spike_depths_filtered >= DEPTH_BAND_3[0]

    spike_times_1 = spike_times_beh_filtered[mask_band1]
    spike_times_2 = spike_times_beh_filtered[mask_band2]
    spike_times_3 = spike_times_beh_filtered[mask_band3]

    print("Building warped profiles...")

    # Build warped profiles for each band
    profiles_1, mean_1, std_1 = build_profiles_for_band(
        spike_times_1, valid_bout_starts, valid_first_licks, valid_last_licks,
        WARPED_PRE_WINDOW_S, WARPED_POST_WINDOW_S, WARPED_TIME_BIN_S,
        WARPED_N_BINS_START_TO_FIRST, WARPED_N_BINS_FIRST_TO_LAST,
    )

    profiles_2, mean_2, std_2 = build_profiles_for_band(
        spike_times_2, valid_bout_starts, valid_first_licks, valid_last_licks,
        WARPED_PRE_WINDOW_S, WARPED_POST_WINDOW_S, WARPED_TIME_BIN_S,
        WARPED_N_BINS_START_TO_FIRST, WARPED_N_BINS_FIRST_TO_LAST,
    )

    profiles_3, mean_3, std_3 = build_profiles_for_band(
        spike_times_3, valid_bout_starts, valid_first_licks, valid_last_licks,
        WARPED_PRE_WINDOW_S, WARPED_POST_WINDOW_S, WARPED_TIME_BIN_S,
        WARPED_N_BINS_START_TO_FIRST, WARPED_N_BINS_FIRST_TO_LAST,
    )

    mean_1_s = gaussian_smooth_reflect_1d(mean_1, WARPED_SMOOTH_SIGMA)
    mean_2_s = gaussian_smooth_reflect_1d(mean_2, WARPED_SMOOTH_SIGMA)
    mean_3_s = gaussian_smooth_reflect_1d(mean_3, WARPED_SMOOTH_SIGMA)
    std_3_s = gaussian_smooth_reflect_1d(std_3, WARPED_SMOOTH_SIGMA)

    print(f"Bouts used: {profiles_1.shape[0]} (band1), {profiles_2.shape[0]} (band2), {profiles_3.shape[0]} (band3)")

    # Build x-axis with visual zones
    n_pre = int(WARPED_PRE_WINDOW_S / WARPED_TIME_BIN_S)
    n_mid1 = WARPED_N_BINS_START_TO_FIRST
    n_mid2 = WARPED_N_BINS_FIRST_TO_LAST
    n_post = int(WARPED_POST_WINDOW_S / WARPED_TIME_BIN_S)

    mid1_width = 1.0 / 3.0
    mid2_start = 1.0 + mid1_width
    post_start_x = mid2_start + 1.0
    x_end = post_start_x + 1.0

    x_pre = np.linspace(0.0, 1.0, n_pre, endpoint=False) + 0.5 / n_pre
    x_mid1 = np.linspace(1.0, 1.0 + mid1_width, n_mid1, endpoint=False) + 0.5 * (mid1_width / n_mid1)
    x_mid2 = np.linspace(mid2_start, post_start_x, n_mid2, endpoint=False) + 0.5 * (1.0 / n_mid2)
    x_post = np.linspace(post_start_x, x_end, n_post, endpoint=False) + 0.5 * (1.0 / n_post)

    x_all = np.concatenate([x_pre, x_mid1, x_mid2, x_post])

    # Plot
    fig, ax = plt.subplots(figsize=(14, 6.2))

    ax.axvspan(0.0, 1.0, color=BG_PRE, alpha=1.0, zorder=0)
    ax.axvspan(1.0, 1.0 + mid1_width, color=BG_MID1, alpha=1.0, zorder=0)
    ax.axvspan(mid2_start, post_start_x, color=BG_MID2, alpha=1.0, zorder=0)
    ax.axvspan(post_start_x, x_end, color=BG_POST, alpha=1.0, zorder=0)

    ax.fill_between(x_all, mean_3_s - std_3_s, mean_3_s + std_3_s,
                    color=STD_COLOR_BAND_3, alpha=0.28, linewidth=0,
                    label=f"{BAND_NAME_3} ± 1 SD", zorder=1)

    ax.plot(x_all, mean_1_s, color=COLOR_BAND_1, linewidth=2.2, label=BAND_NAME_1, zorder=3)
    ax.plot(x_all, mean_2_s, color=COLOR_BAND_2, linewidth=2.2, label=BAND_NAME_2, zorder=3)
    ax.plot(x_all, mean_3_s, color=COLOR_BAND_3, linewidth=2.8, label=BAND_NAME_3, zorder=4)

    ax.axvline(1.0, color=START_COLOR, linewidth=2.2, alpha=0.95, label="Bout start")
    ax.axvline(1.0 + mid1_width, color=FIRSTLICK_COLOR, linewidth=2.2, alpha=0.95, label="First lick")
    ax.axvline(post_start_x, color=ENDLICK_COLOR, linewidth=2.2, alpha=0.95, label="Last lick")

    ax.set_xlim(0.0, x_end)
    ax.set_xticks(
        [0.0, 0.5, 1.0, 1.0 + mid1_width / 2, 1.0 + mid1_width, (mid2_start + post_start_x) / 2, post_start_x, post_start_x + 0.5, x_end],
        ["-3 s", "-1.5 s", "Bout\nstart", "Start →\n1st lick", "First\nlick", "1st → last lick\n(normalized)", "Last\nlick", "+1.5 s", "+3 s"]
    )

    ax.set_xlabel("Average bout timeline", fontsize=12)
    ax.set_ylabel("Spike activity (z-score)", fontsize=12)
    ax.set_title("Average warped valid bout by depth band", fontsize=15, pad=18)

    ax.grid(alpha=0.18, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=6, frameon=False, fontsize=10.5)

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.show()


# Add remaining plot functions: plot_mean_activity and plot_single_bouts
# These would follow a similar pattern...
