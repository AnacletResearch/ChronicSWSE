import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def artifact_summary(spindle_df, artifact_df, spindle_and_artifact_df, summary_df, spindle_color_map, output_path, plot_mode_configs):

    full_output_path = os.path.join(output_path, "artifact_summary")
    os.makedirs(full_output_path, exist_ok=True)

    spindle_labels = list(spindle_color_map.keys())
    spindle_colors = list(spindle_color_map.values())

    n_spindle  = len(spindle_df)
    n_artifact = len(artifact_df)

    amplitudes = spindle_and_artifact_df["raw_amplitude"].dropna().values
    amp_range  = float(amplitudes.max() - amplitudes.min())

    artifact_thresholds = summary_df["raw_amplitude_threshold"].dropna().unique()
    if len(artifact_thresholds) != 1:
        raise ValueError(f"Expected one consistent raw_amplitude_threshold, found {len(artifact_thresholds)}: {artifact_thresholds}")
    artifact_threshold = artifact_thresholds[0]

    score_spindle  = [int((spindle_df["score"] == score).sum())              for score in spindle_labels]
    score_artifact = [int((artifact_df["score"] == score).sum())             for score in spindle_labels]
    score_total    = [int((spindle_and_artifact_df["score"] == score).sum()) for score in spindle_labels]

    dosing_config = plot_mode_configs["dosing"]
    non_dosing_config = plot_mode_configs["non_dosing"]

    control_conditions = [dosing_config["control_condition"]]
    drug_conditions = dosing_config["pool_conditions"]
    baseline_conditions = [non_dosing_config["control_condition"]]
    washout_conditions = non_dosing_config["pool_conditions"]

    control_title = dosing_config["control_short_label"]
    drug_title = dosing_config["pool_short_label"]
    baseline_title = non_dosing_config["control_short_label"]
    washout_title = non_dosing_config["pool_short_label"]
    
    control_spindle_mask = spindle_df["condition"].isin(control_conditions)
    drug_spindle_mask = spindle_df["condition"].isin(drug_conditions)
    baseline_spindle_mask = spindle_df["condition"].isin(baseline_conditions)
    washout_spindle_mask = spindle_df["condition"].isin(washout_conditions)
    
    control_artifact_mask = artifact_df["condition"].isin(control_conditions)
    drug_artifact_mask = artifact_df["condition"].isin(drug_conditions)
    baseline_artifact_mask = artifact_df["condition"].isin(baseline_conditions)
    washout_artifact_mask = artifact_df["condition"].isin(washout_conditions)

    control_spindle_df = spindle_df.loc[control_spindle_mask].copy()
    drug_spindle_df    = spindle_df.loc[drug_spindle_mask].copy()
    baseline_spindle_df = spindle_df.loc[baseline_spindle_mask].copy()
    washout_spindle_df = spindle_df.loc[washout_spindle_mask].copy()
    
    control_artifact_df = artifact_df.loc[control_artifact_mask].copy()
    drug_artifact_df    = artifact_df.loc[drug_artifact_mask].copy()
    baseline_artifact_df = artifact_df.loc[baseline_artifact_mask].copy()
    washout_artifact_df = artifact_df.loc[washout_artifact_mask].copy()

    def plot_score_pie(ax, df, title):
        counts = [int((df["score"] == score).sum()) for score in spindle_labels]
        nonzero = [(score, count, color) for score, count, color in zip(spindle_labels, counts, spindle_colors) if count > 0]
        if not nonzero:
            ax.text(0.5, 0.5, "No detections", ha="center", va="center", transform=ax.transAxes, fontsize=10)
            ax.set_title(f"{title}\n(n=0)", fontsize=10)
            ax.axis("off")
            return

        _, pie_counts, pie_colors = zip(*nonzero)
        wedges, texts, autotexts = ax.pie(
            pie_counts,
            colors=pie_colors,
            startangle=90,
            counterclock=False,
            autopct=lambda pct: f"{pct:.0f}%" if pct > 10 else "",
            pctdistance=0.68,
            labeldistance=1.05,
            textprops={"fontsize": 9},
            wedgeprops={"edgecolor": "black", "linewidth": 0.7})
        
        largest_idx = int(np.argmax(pie_counts))
        autotexts[largest_idx].set_position((0, -0.45))
        autotexts[largest_idx].set_ha("center")
        autotexts[largest_idx].set_va("center")
            
        ax.set_title(f"{title}", fontsize=11, pad=0.5)
        ax.axis("equal")
    
    fig, axes = plt.subplots(2, 5, figsize=(5.5, 4), gridspec_kw={"width_ratios": [2, 1, 1, 1, 1]})
    x_len = np.arange(len(spindle_labels))

    # Panel 1 (top-left): Amplitude distribution histogram
    ax_hist = axes[0, 0]
    ax_hist.hist(amplitudes, bins=50, color="black", edgecolor="white", linewidth=0.3)
    ax_hist.axvline(artifact_threshold, color="#E69F00", linestyle="--", linewidth=2, label=f"Threshold = {artifact_threshold} uV")
    ymax = ax_hist.get_ylim()[1]
    ax_hist.text(artifact_threshold - 0.03 * amp_range, ymax * 0.95, f"Spindle\n({100 * n_spindle / len(amplitudes):.1f}%)",
        ha="right", va="top", color="#CC79A7", fontsize=9)
    ax_hist.text(artifact_threshold + 0.03 * amp_range, ymax * 0.95, f"Artifact\n({100 * n_artifact / len(amplitudes):.1f}%)",
        ha="left", va="top", color="#E69F00", fontsize=9)
    ax_hist.set_xlabel("Raw EEG Amplitude (μV)")
    ax_hist.set_ylabel("Count")
    ax_hist.set_title(f"Detection Amplitudes", fontsize=11)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    
    # Panel 2 (bottom-left): % spindle vs. % artifact detections per sleep-wake score
    ax_pct = axes[1, 0]
    score_pct_spindle  = [100 * spindle_count / total_count if total_count > 0 else 0.0 for spindle_count, total_count in zip(score_spindle, score_total)]
    score_pct_artifact = [100 * artifact_count / total_count if total_count > 0 else 0.0 for artifact_count, total_count in zip(score_artifact, score_total)]
    ax_pct.bar(x_len, score_pct_spindle, color="#CC79A7", edgecolor="black", linewidth=0.7, label="Spindle")
    ax_pct.bar(x_len, score_pct_artifact, bottom=score_pct_spindle, color="#E69F00", edgecolor="black", linewidth=0.7, label="Artifact")
    for xi, (pct_s, pct_a) in enumerate(zip(score_pct_spindle, score_pct_artifact)):
        if pct_a >= 5:
            ax_pct.text(xi, pct_s + pct_a / 2, f"{pct_a:.0f}%", ha="center", va="center", fontsize=9, color="black")
        ax_pct.text(xi, 3, f"{pct_s:.0f}%", ha="center", va="bottom", fontsize=9, color="black")
    ax_pct.set_xticks(x_len)
    ax_pct.set_xticklabels(spindle_labels)
    ax_pct.set_ylim(0, 100)
    ax_pct.set_ylabel("Spindle vs. Artifact (%)")
    ax_pct.set_title("Detections by State", fontsize=11)
    ax_pct.spines["top"].set_visible(False)
    ax_pct.spines["right"].set_visible(False)

    # Panels 3-6: State composition pies for control and CNO/DCZ/C21 days
    plot_score_pie(axes[0, 1], control_spindle_df, control_title)
    plot_score_pie(axes[0, 2], drug_spindle_df, drug_title)
    plot_score_pie(axes[0, 3], baseline_spindle_df, baseline_title)
    plot_score_pie(axes[0, 4], washout_spindle_df, washout_title)
    
    plot_score_pie(axes[1, 1], control_artifact_df, control_title)
    plot_score_pie(axes[1, 2], drug_artifact_df, drug_title)
    plot_score_pie(axes[1, 3], baseline_artifact_df, baseline_title)
    plot_score_pie(axes[1, 4], washout_artifact_df, washout_title)

    plt.subplots_adjust(left=0.04, right=0.99, bottom=0.06, top=0.91, hspace=0.65, wspace=0.15)

    pie_y_shift = 0.3 / fig.get_figheight()
    for ax in axes[:, 1:].ravel():
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 - pie_y_shift, pos.width, pos.height])

    pie_axes = axes[:, 1:].ravel()
    pie_left = min(ax.get_position().x0 for ax in pie_axes)
    pie_right = max(ax.get_position().x1 for ax in pie_axes)
    pie_center_x = (pie_left + pie_right) / 2
    top_row_bottom = min(ax.get_position().y0 for ax in axes[0, 1:])
    bottom_row_top = max(ax.get_position().y1 for ax in axes[1, 1:])
    gap_height = top_row_bottom - bottom_row_top
    top_title_y = ax_hist.get_position().y1 + (6 / 72) / fig.get_figheight() - 0.01
    bottom_title_y = ax_pct.get_position().y1 + (6 / 72) / fig.get_figheight() - 0.008
    legend_y = bottom_row_top + 1 * gap_height

    fig.text(pie_center_x, top_title_y, "Spindle Detections By Sleep-Wake State", ha="center", va="bottom", fontsize=11)
    fig.text(pie_center_x, bottom_title_y, "Artifact Detections By Sleep-Wake State", ha="center", va="bottom", fontsize=11)
    legend_handles = [mpatches.Patch(facecolor=color, edgecolor="black", label=label) for label, color in zip(spindle_labels, spindle_colors)]
    fig.legend(handles=legend_handles, loc="center", bbox_to_anchor=(pie_center_x, legend_y), ncol=len(spindle_labels), fontsize=9, handlelength=0.9, columnspacing=0.8)
    plt.savefig(os.path.join(full_output_path, "Artifact_Summary.png"), dpi=300, bbox_inches="tight")
    plt.show()