import numpy as np
import pandas as pd

def quantify_spindles(raw_EEG, bandpass_EEG, fs, scores_by_sample, spindle_starts, spindle_ends, duration_min, score_labels, spindle_labels, print_summary=True):
    spindle_metrics_list = []
    spindle_counts_by_score = {score: 0 for score in spindle_labels}
    
    for spindle_start, spindle_end in zip(spindle_starts, spindle_ends):
        raw_window = raw_EEG[spindle_start:spindle_end]
        bandpass_window = bandpass_EEG[spindle_start:spindle_end]
        duration_sec = (spindle_end - spindle_start) / fs
        raw_amplitude = np.max(raw_window) - np.min(raw_window)                    # Raw EEG peak-to-peak amplitude
        bandpass_amplitude = np.max(bandpass_window) - np.min(bandpass_window)     # Bandpass EEG peak-to-peak amplitude
        zero_crossings = np.where(np.diff(np.sign(bandpass_window)))[0]
        oscillations = len(zero_crossings) // 2

        scores_during = np.unique(scores_by_sample[spindle_start:spindle_end])
        if len(scores_during) == 1:
            score = scores_during[0]
            spindle_counts_by_score[score] += 1
        else:
            score = "Mixed"
            spindle_counts_by_score["Mixed"] += 1

        spindle_metrics_list.append({
            "start": spindle_start,
            "end": spindle_end,
            "duration_sec": duration_sec,
            "raw_amplitude": raw_amplitude,
            "bandpass_amplitude": bandpass_amplitude,
            "oscillations": oscillations,
            "score": score})
    
    spindle_metrics = pd.DataFrame(spindle_metrics_list, columns=["start", "end", "duration_sec", "raw_amplitude", "bandpass_amplitude", "oscillations", "score"])

    spindle_metrics = spindle_metrics.astype({
        "start": "float64",
        "end": "float64",
        "duration_sec": "float64",
        "raw_amplitude": "float64",
        "bandpass_amplitude": "float64",
        "oscillations": "float64",
        "score": "object"})

    # Compute the number of samples for each score and then convert to minutes
    score_times_min = {score: np.sum(scores_by_sample == score) / fs / 60 for score in spindle_labels}

    # Compute spindle rates per minute
    spindles_per_min = {"overall": sum(spindle_counts_by_score.values()) / duration_min}
    for score in score_labels:
        if score_times_min[score] > 0:
            spindles_per_min[score] = spindle_counts_by_score[score] / score_times_min[score]
        else:
            spindles_per_min[score] = np.nan

    if print_summary:
        print()
        print("Spindle counts by score:")
        print(f"Total: {sum(spindle_counts_by_score.values())}")
        for score, count in spindle_counts_by_score.items():
            print(f"{score}: {count}")

        print()
        print("Time spent in each score (hours):")
        for score in score_labels:
            minutes = score_times_min[score]
            print(f"{score}: {minutes/60:.2f} hr")

        print()
        print("Spindle rates (spindles/minute):")
        print(f"Overall: {spindles_per_min['overall']:.2f} spindles/min")
        for score in score_labels:
            print(f"{score}: {spindles_per_min[score]:.2f} spindles/min")
    
    return spindle_metrics, spindle_counts_by_score, score_times_min, spindles_per_min