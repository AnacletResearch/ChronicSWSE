import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_bins(export_result, output_path):

    metric_results = export_result["metric_results"]
    condition_order = export_result["condition_order"]
    condition_colors = export_result["condition_colors"]
    summary_drugs = export_result["summary_drugs"]
    graph_mode = export_result["graph_mode"]
    analysis_duration_hr = export_result["analysis_duration_hr"]
    bin_duration_hr = export_result["bin_duration_hr"]
    x_ticks = export_result["x_ticks"]
    control_condition = export_result["control_condition"]
    control_short_label = export_result["control_short_label"]
    pool_label = export_result["pool_label"]
    pool_short_label = export_result["pool_short_label"]

    # Prepare output directory
    save_dir = os.path.join(output_path, "sws_binned_metrics")
    os.makedirs(save_dir, exist_ok=True)

    # Prepares plot specifications for graphing (plot_title, plot_label, plot_condition_order)
    if graph_mode == "conditions":
        reference_condition = control_condition
        plot_groups = []
        for comparison_condition in condition_order:
            if comparison_condition != reference_condition:
                plot_specs = [(
                    drug if drug is not None else "",
                    str(drug) if drug is not None else "None",
                    [reference_condition, comparison_condition]) for drug in summary_drugs]
                plot_groups.append((comparison_condition, plot_specs))
    else:
        plot_specs = []
        for drug in summary_drugs:
            plot_title = drug if drug is not None else ""
            plot_label = drug if drug is not None else "None"
            plot_condition_order = metric_results[0]["plot_condition_orders"].get(plot_label, [])
            plot_specs.append((plot_title, plot_label, plot_condition_order))
        plot_groups = [(None, plot_specs)]

    n_metrics = len(metric_results)

    # Plot each group of conditions according to the prepared plot specifications
    for comparison_condition, plot_specs in plot_groups:
        middle_col = len(plot_specs) // 2
        fig_width = 3 * len(plot_specs)
        fig_height = 1.8 if n_metrics == 1 else 3.0
        shared_y = True if n_metrics == 1 else "row"
        fig, axes = plt.subplots(n_metrics, len(plot_specs), figsize=(fig_width, fig_height), sharex=True, sharey=shared_y)

        # Normalize axes to a (metric row x plot_spec column) grid regardless of row/column count
        axes = np.asarray(axes).reshape(n_metrics, len(plot_specs))

        condition_seen = []
        for col_idx, (plot_title, plot_label, plot_condition_order) in enumerate(plot_specs):
            axes[0, col_idx].set_title(str(plot_title), pad=3)

            for row_idx, metric_result in enumerate(metric_results):
                ax = axes[row_idx, col_idx]
                value_prefix = metric_result["value_prefix"]
                plot_summary = metric_result["summary_df"][metric_result["summary_df"]["plot_drug"].eq(plot_label)].copy()
                plot_animals = metric_result["per_animal_df"][metric_result["per_animal_df"]["plot_drug"].eq(plot_label)].copy() if graph_mode == "animal" else pd.DataFrame()

                for condition in plot_condition_order:
                    condition_summary = plot_summary[plot_summary["condition"].eq(condition)].sort_values("graph_bin")
                    x_vals = condition_summary["analysis_bin_mid_hr"].values.astype(float)
                    color = condition_colors.get(condition)
                    if condition not in condition_seen:
                        condition_seen.append(condition)

                    if graph_mode == "animal":
                        for _, animal_data in plot_animals[plot_animals["condition"].eq(condition)].sort_values("graph_bin").groupby("animal", dropna=False):
                            animal_x = animal_data["analysis_bin_mid_hr"].values.astype(float)
                            ax.plot(animal_x, animal_data["metric_value"].values.astype(float), color=color, linewidth=0.7)

                    value_mean = condition_summary[f"{value_prefix}_mean"].values.astype(float)
                    if graph_mode == "animal":
                        ax.plot(x_vals, value_mean, color=color, marker="o", markersize=4)
                    else:
                        value_SEM = condition_summary[f"{value_prefix}_SEM"].fillna(0).values.astype(float)
                        ax.errorbar(x_vals, value_mean, yerr=value_SEM, color=color, marker="s", markersize=4, capsize=2)

                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="black", alpha=0.25)
                ax.set_axisbelow(True)
                ax.set_xlim(0, analysis_duration_hr)
                ax.set_ylim(bottom=0)
                ax.set_xticks(x_ticks)
                ax.set_xticklabels([f"{((x + 3 - 1) % 24) + 1:g}" for x in x_ticks])
                ax.tick_params(axis="both", which="both", labelleft=True, labelbottom=True, pad=2)

        for row_idx, metric_result in enumerate(metric_results):
            axes[row_idx, 0].set_ylabel(metric_result["y_label"], fontsize=10, labelpad=5)
        axes[n_metrics - 1, middle_col].set_xlabel("Zeitgeber Time (hours)", fontsize=10, labelpad=5)

        # Create legend for conditions plotted
        condition_handles = []
        for condition in condition_seen:
            if condition == control_condition:
                label = control_short_label
            elif condition == pool_label:
                label = pool_label
            elif graph_mode == "sem" and control_short_label == "Baseline":
                label = pool_short_label
            else:
                label = condition
            condition_handles.append(Line2D([0], [0], color=condition_colors.get(condition), lw=1.5, label=label))
        axes[0, middle_col].legend(handles=condition_handles, loc="best", frameon=True, fontsize=9, handlelength=0.7, labelspacing=0.25, borderaxespad=0.35, ncol=1)

        if n_metrics > 1:
            fig.align_ylabels(axes[:, 0])
            fig.subplots_adjust(left=0.2, right=1, bottom=0.2, top=1, hspace=0.25, wspace=0.3)

        # Save off plot
        file_tags = " + ".join(metric_result["file_tag"] for metric_result in metric_results)
        if comparison_condition is None:
            plot_name = graph_mode
        else:
            plot_name = f"{graph_mode} {comparison_condition}"
        output_png = os.path.join(save_dir, f"{file_tags} {plot_name} {bin_duration_hr:g} Hr Bins.png")
        plt.savefig(output_png, dpi=300, bbox_inches="tight")
        plt.show()