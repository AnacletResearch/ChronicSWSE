import os
import random
import numpy as np
import matplotlib.pyplot as plt
from plot_colored_signal import plot_colored_signal

def spindle_examples(spindle_starts, spindle_ends, raw_EEG, bandpass_EEG, cubed_RMS, samples_over_min, scores_by_sample, fs, lo_thr, up_thr, first_passband,
    second_passband, score_colors, signal_units, figure_name, output_path, plot_every=None, plot_exact=None, example_label="Spindle", output_subfolder=None, custom=False):
    
    if custom:
        window_sec = 3
    else:
        window_sec = 10
    window_samples = int(window_sec * fs)

    if len(spindle_starts) == 0:
        return

    if output_subfolder is not None:
        output_path = os.path.join(output_path, output_subfolder)
        os.makedirs(output_path, exist_ok=True)

    if plot_every is None:
        num_to_plot = min(5, len(spindle_starts))
        selected_spindles = sorted(random.sample(range(len(spindle_starts)), num_to_plot))
    else:
        selected_spindles = list(range(0, len(spindle_starts), plot_every))

    if plot_exact is not None:
        selected_spindles = plot_exact

    for plot_idx, selected_spindle in enumerate(selected_spindles, start=1):
        spindle_start = spindle_starts[selected_spindle]
        spindle_end = spindle_ends[selected_spindle]
        center = (spindle_start + spindle_end) // 2

        start_idx = max(center - window_samples // 2, 0)                # Cuts off graphing window at start of EEG
        end_idx = min(center + window_samples // 2, len(raw_EEG))       # Cuts off graphing window at end of EEG

        time_window_sec = samples_over_min[start_idx:end_idx] * 60      # Convert from minutes to seconds
        time_window_sec = time_window_sec - time_window_sec[0]
        
        raw_window = raw_EEG[start_idx:end_idx]
        bandpass_window = bandpass_EEG[start_idx:end_idx]
        cubed_RMS_window = cubed_RMS[start_idx:end_idx]
        scores_window = scores_by_sample[start_idx:end_idx]

        spindle_raw_window = raw_EEG[spindle_start:spindle_end]
        raw_p2p = np.max(spindle_raw_window) - np.min(spindle_raw_window)
        spindle_scores = np.unique(scores_by_sample[spindle_start:spindle_end])


        # Raw EEG signal
        if custom:
            fig, axes = plt.subplots(3, 1, figsize=(2, 4), sharex=True)
            line_color = "black"
            axes[0].set_yticks([-300, 0, 300])
        else:
            fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
            line_color = score_colors
        plot_colored_signal(axes[0], time_window_sec, raw_window, scores_window, line_color, line_width=0.6)
        axes[0].set_ylabel(f"Raw EEG ({signal_units})", fontsize=11)
        axes[0].set_title(f"{figure_name}", fontsize=12)

        # Bandpass EEG signal
        plot_colored_signal(axes[1], time_window_sec, bandpass_window, scores_window, line_color, line_width=0.6)
        axes[1].set_ylabel(f"{first_passband}-{second_passband} Hz ({signal_units})", fontsize=11)
        if custom:
            axes[1].set_yticks([-200, 0, 200])
        
        # Cubed RMS EEG signal
        plot_colored_signal(axes[2], time_window_sec, cubed_RMS_window, scores_window, line_color, line_width=0.6)
        axes[2].axhline(lo_thr, color="red", linestyle="--")
        axes[2].axhline(up_thr, color="red")
        axes[2].set_ylabel(f"RMS³ ({signal_units}³)", fontsize=11)
        axes[2].set_xlabel("Time (sec)", fontsize=11)
        if custom:
            axes[2].set_yticks([0, 400000, 800000])

        # Add cyan vertical lines denoting the start and end of the spindle detection
        start_spindle_line = time_window_sec[spindle_start - start_idx]
        
        # Places the end spindle line at the end of the graphing window in case the spindle end extends one point past it
        end_spindle_line   = time_window_sec[min(spindle_end   - start_idx, len(time_window_sec) - 1)]
        
        for ax in axes:
            ax.axvline(start_spindle_line, color="#00FFFF", linestyle="-")
            ax.axvline(end_spindle_line, color="#00FFFF", linestyle="-")
            ax.set_xticks(np.arange(np.floor(time_window_sec[0]), np.ceil(time_window_sec[-1]) + 1, 1))
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    
        fig.align_ylabels(axes)
        plt.tight_layout()

        if plot_every is None:
            full_figure_name = f"{figure_name} {example_label} #{selected_spindle}.png"
        else:
            full_figure_name = f"{figure_name} {example_label} {plot_idx:03d} p2p {raw_p2p:.1f}.png"

        figure_path = os.path.join(output_path, full_figure_name)
        plt.savefig(figure_path, dpi=300, bbox_inches="tight")
        plt.close(fig)