import os
import numpy as np
import matplotlib.pyplot as plt

def plot_band(scores, score_labels, score_colors, figure_name, output_path):
    freq_bins = [f"{hz:g} Hz" for hz in np.arange(0.5, 59.5, 0.5)]
    freqs = np.arange(0.5, 59.5, 0.5)

    fig, ax = plt.subplots(figsize=(4, 3))

    # All epochs combined in black
    ax.plot(freqs, scores[freq_bins].mean(axis=0).values, color="black", linewidth=1.5, label="All")

    # Per sleep-wake state
    for score_label in score_labels:
        current_scores = scores[scores["score"] == score_label]
        if len(current_scores) > 0:
            ax.plot(freqs, current_scores[freq_bins].mean(axis=0).values, color=score_colors[score_label], linewidth=1.5, label=score_label)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (µV²)")
    ax.set_title(f"{figure_name} Sleep-Wake State Power Spectrums")
    ax.set_xlim(0, 59)
    ax.set_xticks(np.arange(0, 60, 5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(framealpha=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, f"{figure_name} Sleep-Wake State Power Spectrums.png"), dpi=300, bbox_inches="tight")
    plt.show()
