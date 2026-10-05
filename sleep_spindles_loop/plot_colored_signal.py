import numpy as np

def plot_colored_signal(ax, time, signal, scores, score_colors, line_width = 0.4):
    time = np.array(time)
    signal = np.array(signal)
    scores = np.array(scores)
    
    # Find segment boundaries where sleep-wake score changes
    change_idx = np.where(scores[:-1] != scores[1:])[0] + 1
    segments = np.split(np.arange(len(time)), change_idx)
    
    for seg in segments:
        if isinstance(score_colors, str):
            color = score_colors
        else:
            color = score_colors.get(scores[seg[0]], "gray")

        ax.plot(time[seg], signal[seg], color=color, lw=line_width)