import numpy as np

def spindle_detection(cubed_RMS, raw_EEG, fs, threshold_setting_duration_hr, lo_thr_mult, up_thr_mult,
    min_duration_sec, max_duration_sec, ISI_sec, raw_amplitude_threshold, signal_units):
    
    # Set the threshold based on the specified duration of the recording
    threshold_setting_samples = int(round(threshold_setting_duration_hr * 3600 * fs))
    threshold_cubed_RMS = cubed_RMS[:threshold_setting_samples]
    mean_cubed_RMS = np.mean(threshold_cubed_RMS)
    lo_thr = lo_thr_mult * mean_cubed_RMS
    up_thr = up_thr_mult * mean_cubed_RMS

    # Set the minimum, maximum, and ISI sample counts based on the duration criteria
    min_samples = int(min_duration_sec * fs)
    max_samples = int(max_duration_sec * fs)
    ISI_samples = int(ISI_sec * fs)

    # Detect peaks above upper threshold
    above_upper = cubed_RMS > up_thr

    # Find contiguous regions above upper threshold
    event_edges = np.diff(above_upper.astype(int))
    event_starts = np.where(event_edges == 1)[0] + 1
    event_ends = np.where(event_edges == -1)[0] + 1

    # np.diff only detects transitions, so if the signal starts or ends while above the upper threshold, there is no corresponding rising/falling edge
    # Inserting a placeholder keeps starts and ends paired. These edge events will be excluded by the lower threshold crossing check below
    if above_upper[0]:
        event_starts = np.insert(event_starts, 0, 0)
    if above_upper[-1]:
        event_ends = np.append(event_ends, len(cubed_RMS))

    # Refine start/end using lower threshold
    refined_starts = []
    refined_ends = []

    for event_start, event_end in zip(event_starts, event_ends):
        # Extend left to where RMS drops below lower threshold
        while event_start > 0 and cubed_RMS[event_start] > lo_thr:
            event_start -= 1
        # Extend right to where RMS drops below lower threshold
        while event_end < len(cubed_RMS) - 1 and cubed_RMS[event_end] > lo_thr:
            event_end += 1
        # Exclude spindles that hit the edge of the window without crossing back under the lower threshold on both sides
        if cubed_RMS[event_start] > lo_thr or event_end >= len(cubed_RMS) or cubed_RMS[event_end] > lo_thr:
            continue
        refined_starts.append(event_start)
        refined_ends.append(event_end)

    # Apply duration criteria
    final_starts = []
    final_ends = []

    for refined_start, refined_end in zip(refined_starts, refined_ends):
        duration = refined_end - refined_start
        if duration >= min_samples and duration <= max_samples:
            final_starts.append(refined_start)
            final_ends.append(refined_end)

    # Merge events closer than ISI
    spindle_starts = []
    spindle_ends = []

    if final_starts:
        current_start = final_starts[0]
        current_end = final_ends[0]

        for final_start, final_end in zip(final_starts[1:], final_ends[1:]):
            if final_start - current_end <= ISI_samples:
                current_end = final_end
            else:
                spindle_starts.append(current_start)
                spindle_ends.append(current_end)
                current_start = final_start
                current_end = final_end
        spindle_starts.append(current_start)
        spindle_ends.append(current_end)

    # Re-apply max duration filter after merging, since merging can create spindles longer than max_duration_sec
    if spindle_starts:
        filtered_pairs = [(start, end) for start, end in zip(spindle_starts, spindle_ends) if (end - start) <= max_samples]
        spindle_starts, spindle_ends = (list(t) for t in zip(*filtered_pairs)) if filtered_pairs else ([], [])

    # Split detections by raw EEG peak-to-peak amplitude using the detected spindle bounds
    retained_starts = []
    retained_ends = []
    artifact_starts = []
    artifact_ends = []

    for spindle_start, spindle_end in zip(spindle_starts, spindle_ends):
        raw_window = raw_EEG[spindle_start:spindle_end]
        raw_amplitude = np.max(raw_window) - np.min(raw_window)

        if raw_amplitude > raw_amplitude_threshold:
            artifact_starts.append(spindle_start)
            artifact_ends.append(spindle_end)
        else:
            retained_starts.append(spindle_start)
            retained_ends.append(spindle_end)

    excluded_raw_artifacts = len(artifact_starts)

    print()
    print(f"Lower threshold: {lo_thr:.2f}")
    print(f"Upper threshold: {up_thr:.2f}")
    print(f"Excluded {excluded_raw_artifacts} spindles with raw amplitude > {raw_amplitude_threshold:.1f} {signal_units}")
    print(f"Detected {len(retained_starts)} spindles")
    
    return retained_starts, retained_ends, artifact_starts, artifact_ends, lo_thr, up_thr, excluded_raw_artifacts, mean_cubed_RMS