import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def spindle_pie(score_times_min, spindle_counts_by_score, spindles_per_min, spindle_labels, score_labels, score_colors, figure_name, output_path):
    pie_colors = {"Wake": score_colors["Wake"], "SWS": score_colors["SWS"], "REMS": score_colors["REMS"], "Mixed": "gray"}
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    fig.suptitle(f"{figure_name} Sleep-Wake State Distributions")

    time_keys = [score for score in score_labels if score in score_times_min]
    time_sizes = [score_times_min[score] for score in time_keys]
    time_colors = [pie_colors[k] for k in time_keys]

    _, _, autotexts1 = axes[0].pie(time_sizes, colors=time_colors, startangle=90, radius=1.0,
        wedgeprops=dict(edgecolor='w'), autopct=lambda p: f"{p:.1f}%" if p > 3 else "", pctdistance=0.7)

    for autotext in autotexts1:
        autotext.set_fontsize(12)
    
    axes[0].set_title("Sleep-Wake State Distribution")

    spindle_keys = [score for score in spindle_labels if score in spindle_counts_by_score and spindle_counts_by_score[score] > 0]
    spindle_sizes = [spindle_counts_by_score[score] for score in spindle_keys]
    spindle_total = sum(spindle_sizes)
    spindle_colors = [pie_colors[k] for k in spindle_keys]

    wedges2, texts2, autotexts2 = axes[1].pie(spindle_sizes, colors=spindle_colors, startangle=90, radius=1.0,
        wedgeprops=dict(edgecolor='w'), autopct=lambda p: f"{p:.1f}%" if p > 3 else "", pctdistance=0.7)

    for autotext in autotexts2:
        autotext.set_fontweight("bold")
        autotext.set_fontsize(12)
    
    axes[1].text(0, 0, f"Spindles\n{spindle_total}", ha="center", va="center", fontsize=14, fontweight="bold")
    axes[1].set_title("Spindle Counts by Sleep-Wake State")
    
    legend_keys = [score for score in spindle_labels if score in pie_colors]
    legend_handles = [mpatches.Patch(color=pie_colors[score], label=score) for score in legend_keys]
    axes[0].legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.05, 0.5), framealpha=0.8)

    rate_values = [spindles_per_min.get(score, np.nan) for score in score_labels]
    rate_colors = [pie_colors[score] for score in score_labels]

    axes[2].bar(score_labels, rate_values, color=rate_colors)
    axes[2].set_ylabel("Spindles per Minute")
    axes[2].set_title("Spindle Rates by Sleep-Wake State")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout()
    full_figure_name = f"{figure_name} State Distributions.png"
    plt.savefig(os.path.join(output_path, full_figure_name), dpi=300, bbox_inches="tight")
    plt.show()
