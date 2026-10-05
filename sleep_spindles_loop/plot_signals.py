import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from plot_colored_signal import plot_colored_signal

def plot_signals(raw_EEG, raw_EMG, fs, signal_units, scores, scores_over_min_x, duration_min,
    epoch_len, samples_over_min, scores_by_sample, score_colors, figure_name, output_path):
    
    epoch_width = epoch_len / 60
    fig, axes = plt.subplots(nrows=5, ncols=1, figsize=(12,8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1, 1, 1]})
    bar_colors = [score_colors[score] for score in scores["score"]]

    plot_colored_signal(axes[0], samples_over_min, raw_EEG, scores_by_sample, score_colors)
    EEG_min, EEG_max = np.min(raw_EEG), np.max(raw_EEG)
    EEG_margin = (EEG_max - EEG_min) * 0.02
    axes[0].set_ylim(EEG_min - EEG_margin, EEG_max + EEG_margin)
    axes[0].set_ylabel(f"Raw EEG ({signal_units})")

    plot_colored_signal(axes[1], samples_over_min, raw_EMG, scores_by_sample, score_colors)
    EMG_min, EMG_max = np.min(raw_EMG), np.max(raw_EMG)
    EMG_margin = (EMG_max - EMG_min) * 0.02
    axes[1].set_ylim(EMG_min - EMG_margin, EMG_max + EMG_margin)
    axes[1].set_ylabel(f"Raw EMG ({signal_units})")

    axes[2].bar(scores_over_min_x, scores["delta"], width=epoch_width, color=bar_colors, align="edge")
    axes[2].set_ylim(0, np.max(scores["delta"]) * 1.05)
    axes[2].set_ylabel(f"Delta Power ({signal_units}²)")

    axes[3].bar(scores_over_min_x, scores["theta_ratio"], width=epoch_width, color=bar_colors, align="edge")
    axes[3].set_ylim(0, np.max(scores["theta_ratio"]) * 1.05)
    axes[3].set_ylabel("Theta Ratio")

    axes[4].bar(scores_over_min_x, scores["emg"], width=epoch_width, color=bar_colors, align="edge")
    axes[4].set_ylim(0, np.max(scores["emg"]) * 1.05)
    axes[4].set_ylabel(f"EMG Integral ({signal_units})")
    axes[4].set_xlabel("Time (minutes)")

    plt.suptitle(figure_name)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.relim()
        ax.set_xlim(0, duration_min)
        
        tick_step = 30
        last_tick = tick_step * np.floor(duration_min / tick_step)
        ax.set_xticks(np.arange(0, last_tick + tick_step, tick_step))
    
    legend_handles = [mpatches.Patch(color=score_colors[score], label=score) for score in ["Wake", "SWS", "REMS"] if score in score_colors]
    axes[0].legend(handles=legend_handles, loc='best', framealpha=0.8)
    fig.align_ylabels(axes)
    plt.tight_layout(pad=2.5)
    
    full_figure_name = f"{figure_name} Signals.png"
    figure_path = os.path.join(output_path, full_figure_name)
    plt.savefig(figure_path, dpi=300, bbox_inches='tight')