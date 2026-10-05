import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

def spindle_raster(spindle_starts, samples_over_min, scores_by_sample, fs, score_labels, score_colors, figure_name, output_path, zt_axis=False):
    spindle_starts_min = np.array(spindle_starts) / fs / 60
    spindle_starts_min = np.sort(spindle_starts_min)

    fig, ax = plt.subplots(figsize=(4.75, 2))

    # Background shading for sleep-wake scores
    for score in np.unique(scores_by_sample):
        mask = (scores_by_sample == score)
        edges = np.diff(mask.astype(int))
        starts = np.where(edges == 1)[0] + 1
        ends = np.where(edges == -1)[0] + 1
        if mask[0]:
            starts = np.insert(starts, 0, 0)
        if mask[-1]:
            ends = np.append(ends, len(mask))
        for s, e in zip(starts, ends):
            ax.axvspan(samples_over_min[s], samples_over_min[e-1], color=score_colors[score], alpha=0.3)

    # Raster with automatic row stacking
    spindle_rows = []
    row_height = 0.5
    for tick in spindle_starts_min:
        placed = False
        for row_idx, row_times in enumerate(spindle_rows):
            if np.all(np.abs(row_times - tick) > (row_height * 2.5)):
                spindle_rows[row_idx].append(tick)
                placed = True
                break
        if not placed:
            spindle_rows.append([tick])

    for row_idx, row_times in enumerate(spindle_rows):
        y = 1 + row_idx * row_height
        ax.vlines(row_times, y - 0.4*row_height, y + 0.4*row_height, color='k', linewidth=0.6)

    x_max = samples_over_min[-1] + 1/fs     # Small adjustment to make sure that the last 30-minute x-tick is included similar to the plot_signals function
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 1 + len(spindle_rows)*row_height)
    
    tick_step = 30
    last_tick = tick_step * np.floor(x_max / tick_step)
    ax.set_xticks(np.arange(0, last_tick + tick_step, tick_step))
    ax.set_yticks([])
    
    if zt_axis:
        ax.set_xlim(0, 180)
        ax.set_xticks([0, 60, 120, 180])
        ax.set_xticklabels([3, 4, 5, 6])
        ax.set_xlabel("Zeitgeber Time (hours)", fontsize=10)
    else:
        ax.set_xlabel("Time (min)", fontsize=10)
    
    ax.set_title(f"{figure_name}", fontsize=11)

    handles = [mlines.Line2D([], [], color='k', marker='|', linestyle='None', markersize=10, markeredgewidth=1, label='Spindle')]
    for score in score_labels:
        if score in np.unique(scores_by_sample):
            handles.append(mpatches.Patch(color=score_colors[score], alpha=0.3, label=score))
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.03, 0.5), borderaxespad=0, fontsize=9)

    figure_path = os.path.join(output_path, f"{figure_name} Raster.png")
    plt.savefig(figure_path, dpi=300, bbox_inches='tight')
    plt.show()
