import os
import numpy as np
import matplotlib.pyplot as plt

def spindle_violins(spindle_metrics, signal_units, spindle_labels, score_colors, figure_name, output_path):
    metrics = [("bandpass_amplitude", f"Bandpass Amplitude ({signal_units})"), ("duration_sec", "Duration (s)"), ("oscillations", "Oscillations (#)")]
    
    fig, axes = plt.subplots(1, 3, figsize=(6, 3))
    for ax, (column_name, ylabel) in zip(axes, metrics):
        spindle_counts = []
        data_to_plot = []

        for score in spindle_labels:
            score_vals = spindle_metrics.loc[spindle_metrics["score"] == score, column_name].dropna().values
            spindle_counts.append(len(score_vals))
            data_to_plot.append(score_vals if len(score_vals) > 0 else None)

        for i, score_vals in enumerate(data_to_plot):
            if score_vals is not None:
                parts = ax.violinplot([score_vals], positions=[i+1], showmeans=False, showmedians=False, showextrema=False)
                body = parts["bodies"][0]
                body.set_facecolor(score_colors.get(spindle_labels[i], "gray"))
                body.set_edgecolor("black")
                body.set_alpha(1)

                median = np.median(score_vals)
                verts = body.get_paths()[0].vertices
                idx = np.abs(verts[:, 1] - median).argmin()
                left = np.min(verts[verts[:, 1] == verts[idx, 1], 0])
                right = np.max(verts[verts[:, 1] == verts[idx, 1], 0])
                ax.hlines(median, left, right, color="black", linewidth=2)

                q25, q75 = np.percentile(score_vals, [25, 75])
                for val in [q25, q75]:
                    idx = np.abs(verts[:, 1] - val).argmin()
                    left = np.min(verts[verts[:, 1] == verts[idx, 1], 0])
                    right = np.max(verts[verts[:, 1] == verts[idx, 1], 0])
                    ax.hlines(val, left, right, color="black", linestyle="dotted", linewidth=1.5)

        xtick_labels = [f"{s}\n(n={count})" for s, count in zip(spindle_labels, spindle_counts)]
        ax.set_xticks(np.arange(1, len(spindle_labels)+1))
        ax.set_xticklabels(xtick_labels)

        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle(f"{figure_name} Spindle Metrics by Sleep-Wake State")
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f"{figure_name} Violin.png"), dpi=300)
    plt.show()
