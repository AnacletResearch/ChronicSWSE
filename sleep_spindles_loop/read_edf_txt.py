import pandas as pd
import numpy as np
import pyedflib

def read_edf_txt(edf_path, txt_path, channels, run_date, file_start_date, analysis_start_time,
    analysis_duration_hr, epoch_len, total_signal_factor, total_power_factor, FFT_columns, expected_edf_ranges):  
    
    with open(txt_path, "r", encoding="utf-8-sig", errors="replace") as f:
        input_txt = pd.DataFrame([line.rstrip("\r\n") for line in f]) 
    
    scores_full = input_txt[0].str.split("\t", expand=True)
    scores_full = scores_full[scores_full[1].astype(str).str.isdigit()]    # Keep only numeric epoch rows

    # Build column rename map: base columns + optional duplicate columns + frequency bins
    rename_map = {0: "timestamp", 1: "epoch", 2: "score", 3: "delta", 4: "theta_ratio", 5: "emg"}
    scores_full = scores_full.rename(columns=rename_map)
    
    timestamp_raw = scores_full["timestamp"].astype(str).str.strip()
    if timestamp_raw.iloc[0].startswith("01."):
        parts = timestamp_raw.str.extract(r"^(?P<day>\d+)\.(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})$")
        txt_start_datetime = pd.Timestamp.combine(file_start_date, pd.Timestamp("11:00:00").time())
        elapsed = (pd.to_timedelta(parts["day"].astype(int) - 1, unit="D")
            + pd.to_timedelta(parts["hour"].astype(int), unit="h")
            + pd.to_timedelta(parts["minute"].astype(int), unit="m")
            + pd.to_timedelta(parts["second"].astype(int), unit="s"))
        scores_full["timestamp"] = txt_start_datetime + elapsed
    else:
        scores_full["timestamp"] = pd.to_datetime(timestamp_raw)
    
    scores_full["epoch"] = scores_full["epoch"].astype(int)
    
    # Rename duplicate and frequency bin columns if FFT_columns is True
    if FFT_columns:
        duplicate_map = {6: "epoch_duplicate", 7: "score_duplicate", 8: "timestamp_duplicate"}
        for idx, name in duplicate_map.items():
            if idx in scores_full.columns:
                rename_map[idx] = name

        # Add frequency bin columns starting from index 9: 0 Hz, 0.5 Hz, 1 Hz, ...
        n_cols = scores_full.shape[1]
        for idx in range(9, n_cols):
            freq_hz = (idx - 9) * 0.5
            rename_map[idx] = f"{freq_hz:g} Hz"
        scores_full = scores_full.rename(columns=rename_map)

    # For a single file, adjust epoch numbers to start from 0 like all other text files
    if "C21-DCZ-CNO 210618 10AM.txt" in txt_path and "CA382" not in txt_path:
        scores_full["epoch"] = scores_full["epoch"] - scores_full["epoch"].min()

    # Determine the start and end datetimes for the analysis window
    txt_start_datetime = scores_full["timestamp"].iloc[0]
    analysis_start_datetime = pd.Timestamp.combine(run_date, analysis_start_time)
    duration_min = float(analysis_duration_hr) * 60
    duration_sec = float(duration_min) * 60
    analysis_end_datetime = analysis_start_datetime + pd.to_timedelta(duration_sec, unit="s")

    # Filter the scores_full DataFrame to include only rows within the analysis window
    scores = scores_full[(scores_full["timestamp"] >= analysis_start_datetime) & (scores_full["timestamp"] <  analysis_end_datetime)].copy()

    # Validate duplicate columns against originals for analysis range only
    if "epoch_duplicate" in scores.columns:
        duplicate = pd.to_numeric(scores["epoch_duplicate"], errors="coerce")
        mask = duplicate.notna()
        mismatches = scores.loc[mask & (duplicate[mask].astype(int) != scores.loc[mask, "epoch"])]
        if len(mismatches) > 0:
            raise ValueError(f"epoch_duplicate mismatch in {len(mismatches)} row(s):\n{mismatches[['epoch', 'epoch_duplicate']].to_string()}")

    if "score_duplicate" in scores.columns:
        mask = scores["score_duplicate"].notna() & (scores["score_duplicate"].astype(str).str.strip() != "")
        score_match = (scores["score"].astype(str).str.strip() == scores["score_duplicate"].astype(str).str.strip())
        mismatches = scores.loc[mask & ~score_match]
        if len(mismatches) > 0:
            raise ValueError(f"score_duplicate mismatch in {len(mismatches)} row(s):\n{mismatches[['score', 'score_duplicate']].to_string()}")

    if "timestamp_duplicate" in scores.columns:
        duplicate = pd.to_datetime(scores["timestamp_duplicate"], errors="coerce")
        mask = duplicate.notna()
        mismatches = mask & (duplicate != scores["timestamp"])
        if mismatches.any():
            raise ValueError(f"timestamp_duplicate mismatch in {mismatches.sum()} row(s):\n{scores.loc[mismatches, ['timestamp', 'timestamp_duplicate']].to_string()}")

    # Relabel score names
    scores["score"] = scores["score"].replace({"W": "Wake", "NR": "SWS", "R": "REMS"})

    # Convert relevant columns to float
    scores[["delta", "theta_ratio", "emg"]] = scores[["delta", "theta_ratio", "emg"]].astype(float)
    
    # Special artifact fix for 250326 CAD253/CAD244 BL Ctl-Jelly ZT3 TXT files. Replace epochs 9058-9071 with the median values
    is_250326_artifact_file = ("250326 CAD253,244,248,246,250,249 CNO-DCZ-C21-Jelly ZT3.0001" in str(edf_path) and
        ("CAD244 BL Ctl-Jelly ZT3 250326 scored" in str(txt_path) or "CAD244 BL Ctl-Jelly ZT3 250326 scored+FFT" in str(txt_path)
        or "CAD253 BL Ctl-Jelly ZT3 250326 scored" in str(txt_path) or "CAD253 BL Ctl-Jelly ZT3 250326 scored+FFT" in str(txt_path)))

    # Compute delta from frequency bins (0.5-4.0 Hz) and total power (0.5-59 Hz), convert V² → µV²
    if FFT_columns:
        delta_freq_cols = [f"{hz:g} Hz" for hz in np.arange(0.5, 4.5, 0.5)]
        sigma_freq_cols = [f"{hz:g} Hz" for hz in np.arange(10, 15, 0.5)]
        total_power_freq_cols = [f"{hz:g} Hz" for hz in np.arange(0.5, 59.5, 0.5)]    
        total_power_no_sigma_freq_cols = [f"{hz:g} Hz" for hz in np.concatenate([np.arange(0.5, 10, 0.5), np.arange(15, 59.5, 0.5)])]

        # Drop rows where all frequency bin columns are empty strings (trailing rows at end of file)
        freq_empty = scores[total_power_freq_cols].apply(lambda col: col.astype(str).str.strip() == "")
        all_empty_rows = freq_empty.all(axis=1)
        some_empty_rows = freq_empty.any(axis=1) & ~all_empty_rows
        if some_empty_rows.any():
            raise ValueError(f"Partial empty frequency bin values found in {some_empty_rows.sum()} row(s) at indices: {scores.index[some_empty_rows].tolist()}")
        
        scores = scores[~all_empty_rows].reset_index(drop=True)
        scores[total_power_freq_cols] = scores[total_power_freq_cols].astype(float)

        if is_250326_artifact_file:
            artifact_mask = scores["epoch"].between(9058, 9071)
            reference_mask = ~artifact_mask
            keep_cols = ["timestamp", "epoch", "score", "epoch_duplicate", "score_duplicate", "timestamp_duplicate"]
            median_cols = [col for col in scores.columns
                if col not in keep_cols and pd.api.types.is_numeric_dtype(scores[col])]
            median_values = scores.loc[reference_mask, median_cols].median()
            scores.loc[artifact_mask, median_cols] = median_values.to_numpy()
        
        delta_idx = scores.columns.get_loc("delta")
        scores["delta"] = scores[delta_freq_cols].sum(axis=1) * total_power_factor

        # Overwrite the scorer's delta column in-place with frequency-bin-derived values
        sigma_power = scores[sigma_freq_cols].sum(axis=1) * total_power_factor
        total_power = scores[total_power_freq_cols].sum(axis=1) * total_power_factor
        total_power_no_sigma = scores[total_power_no_sigma_freq_cols].sum(axis=1) * total_power_factor
        norm_delta = scores["delta"] / total_power
        norm_delta_no_sigma = scores["delta"] / total_power_no_sigma
        scores.insert(delta_idx + 1, "total_power", total_power)
        scores.insert(delta_idx + 2, "norm_delta", norm_delta)
        scores.insert(delta_idx + 3, "sigma_power", sigma_power)
        scores.insert(delta_idx + 4, "total_power_no_sigma", total_power_no_sigma)
        scores.insert(delta_idx + 5, "norm_delta_no_sigma", norm_delta_no_sigma)

    # Convert TXT signal values: EMG integral is in V → signal units
    scores["emg"] = scores["emg"] * total_signal_factor

    # If TXT timestamps have no seconds (all :00), interpolate sub-minute seconds using epoch length.
    if (scores["timestamp"].dt.second == 0).all():
        interp_seconds = pd.to_timedelta([(i * epoch_len) % 60 for i in range(len(scores))], unit="s")
        scores = scores.copy()
        scores["timestamp"] = scores["timestamp"] + interp_seconds

    # Create vector of epoch times in minutes relative to analysis start. Use timestamps directly so bars align correctly even when TXT and EDF start times differ
    scores_over_min_x = (scores["timestamp"] - analysis_start_datetime).dt.total_seconds() / 60

    edf = pyedflib.EdfReader(edf_path)
    n_channels = edf.signals_in_file

    # Check that EDF physical and digital ranges are consistent within the file and raise errors if not
    edf_header_rows = []

    for channel in channels:
        label = edf.getLabel(channel)
        channel_fs = edf.getSampleFrequency(channel)
        physical_min = float(edf.getPhysicalMinimum(channel))
        physical_max = float(edf.getPhysicalMaximum(channel))
        digital_min = int(edf.getDigitalMinimum(channel))
        digital_max = int(edf.getDigitalMaximum(channel))
        physical_dimension = edf.getPhysicalDimension(channel)

        edf_header_rows.append({
            "channel": channel,
            "label": label,
            "sampling_frequency": channel_fs,
            "physical_min": physical_min,
            "physical_max": physical_max,
            "digital_min": digital_min,
            "digital_max": digital_max,
            "physical_dimension": physical_dimension,
            "physical_per_digital_count": ((physical_max - physical_min) / (digital_max - digital_min))})

    physical_mins = [row["physical_min"] for row in edf_header_rows]
    physical_maxs = [row["physical_max"] for row in edf_header_rows]
    digital_mins = [row["digital_min"] for row in edf_header_rows]
    digital_maxs = [row["digital_max"] for row in edf_header_rows]
    physical_dimensions = [row["physical_dimension"] for row in edf_header_rows]
    sampling_frequencies = [row["sampling_frequency"] for row in edf_header_rows]

    if not np.allclose(physical_mins, physical_mins[0]):
        raise ValueError(f"EDF physical minimum differs across channels: {edf_header_rows}")

    if not np.allclose(physical_maxs, physical_maxs[0]):
        raise ValueError(f"EDF physical maximum differs across channels: {edf_header_rows}")

    if len(set(digital_mins)) > 1:
        raise ValueError(f"EDF digital minimum differs across channels: {edf_header_rows}")

    if len(set(digital_maxs)) > 1:
        raise ValueError(f"EDF digital maximum differs across channels: {edf_header_rows}")

    if len(set(physical_dimensions)) > 1:
        raise ValueError(f"EDF physical dimensions differ across channels: {edf_header_rows}")

    if not np.allclose(sampling_frequencies, sampling_frequencies[0]):
        raise ValueError(f"EDF sampling frequency differs across channels: {edf_header_rows}")

    # Save off one set of metadata for the EDF since it is consistent across channels
    edf_metadata = {
        "EDF_physical_min": physical_mins[0],
        "EDF_physical_max": physical_maxs[0],
        "EDF_digital_min": digital_mins[0],
        "EDF_digital_max": digital_maxs[0],
        "EDF_physical_dimension": physical_dimensions[0],
        "EDF_actual_physical_per_digital_count": ((physical_maxs[0] - physical_mins[0]) / (digital_maxs[0] - digital_mins[0]))}
    
    fs = sampling_frequencies[0]

    # Check that the digital min and max values are as expected based on file date
    file_date = pd.Timestamp(file_start_date)
    matching_range = None
    
    for edf_range in expected_edf_ranges:
        start_date = edf_range["start_date"]
        end_date = edf_range["end_date"]

        if end_date is None:
            if file_date >= start_date:
                matching_range = edf_range
                break
        else:
            if start_date <= file_date <= end_date:
                matching_range = edf_range
                break

    if matching_range is None:
        raise ValueError(f"No expected EDF range defined for file date {file_date.date()}: {edf_path}")

    if edf_metadata["EDF_digital_min"] != matching_range["expected_digital_min"]:
        raise ValueError(
            f"Unexpected EDF digital min for {edf_path}: "
            f"found {edf_metadata['EDF_digital_min']}, "
            f"expected {matching_range['expected_digital_min']}")

    if edf_metadata["EDF_digital_max"] != matching_range["expected_digital_max"]:
        raise ValueError(
            f"Unexpected EDF digital max for {edf_path}: "
            f"found {edf_metadata['EDF_digital_max']}, "
            f"expected {matching_range['expected_digital_max']}")

    if not np.isclose(edf_metadata["EDF_physical_min"], matching_range["expected_physical_min"]):
        raise ValueError(
            f"Unexpected EDF physical min for {edf_path}: "
            f"found {edf_metadata['EDF_physical_min']}, "
            f"expected {matching_range['expected_physical_min']}")

    if not np.isclose(edf_metadata["EDF_physical_max"], matching_range["expected_physical_max"]):
        raise ValueError(
            f"Unexpected EDF physical max for {edf_path}: "
            f"found {edf_metadata['EDF_physical_max']}, "
            f"expected {matching_range['expected_physical_max']}")

    # Apply correction for EDFs with a different digital range setting
    reference_range = next(
        edf_range for edf_range in expected_edf_ranges
        if edf_range.get("use_as_scale_reference", False))

    reference_physical_per_digital_count = (
        (reference_range["expected_physical_max"] - reference_range["expected_physical_min"]) /
        (reference_range["expected_digital_max"] - reference_range["expected_digital_min"]))

    actual_physical_per_digital_count = edf_metadata["EDF_actual_physical_per_digital_count"]

    if matching_range.get("apply_range_correction", False):
        edf_range_correction_factor = (reference_physical_per_digital_count / actual_physical_per_digital_count)
    else:
        edf_range_correction_factor = 1.0
        
    EDF_corrected_physical_per_digital_count = (actual_physical_per_digital_count * edf_range_correction_factor)
    edf_metadata["EDF_corrected_physical_per_digital_count"] = EDF_corrected_physical_per_digital_count
    range_correction_verified = np.isclose(EDF_corrected_physical_per_digital_count, reference_physical_per_digital_count)
    
    edf_metadata["EDF_range_label"] = matching_range["range_label"]
    
    if range_correction_verified and not np.isclose(edf_range_correction_factor, 1.0):
        print(
            f"EDF RANGE CORRECTION APPLIED: {edf_path}\n"
            f"  file date: {file_date.date()}\n"
            f"  EDF range label: {matching_range['range_label']}\n"
            f"  digital range: {edf_metadata['EDF_digital_min']} to {edf_metadata['EDF_digital_max']}\n"
            f"  physical range: {edf_metadata['EDF_physical_min']} to {edf_metadata['EDF_physical_max']} {edf_metadata['EDF_physical_dimension']}\n"
            f"  original physical/count: {edf_metadata['EDF_actual_physical_per_digital_count']}\n"
            f"  corrected physical/count: {edf_metadata['EDF_corrected_physical_per_digital_count']}\n"
            f"  reference physical/count: {reference_physical_per_digital_count}\n"
            f"  correction factor: {edf_range_correction_factor}\n"
            f"  correction verified: {range_correction_verified}"
        )
    elif not range_correction_verified:
        raise ValueError(
            f"Corrected EDF physical/count does not match reference for {edf_path}: "
            f"original {edf_metadata['EDF_actual_physical_per_digital_count']}, "
            f"corrected {EDF_corrected_physical_per_digital_count}, "
            f"reference {reference_physical_per_digital_count}")

    # Use the EDF's own start time to compute the sample offset — avoids misalignment if TXT and EDF started at different times
    edf_start_datetime = pd.Timestamp(edf.getStartdatetime())
    edf_start_offset_sec = (analysis_start_datetime - edf_start_datetime).total_seconds()
    start_sample = int(edf_start_offset_sec * fs)
    duration_samples = int(duration_sec * fs)

    raw_signals = [edf.readSignal(channel, start_sample, duration_samples) for channel in channels]

    channel_units = [edf.getPhysicalDimension(ch) for ch in channels]
    channel_labels = [edf.getLabel(ch) for ch in channels]

    raw_EEG, raw_EMG = raw_signals

    # Convert EDF signals from V (with amplifier factor applied) to signal units
    corrected_signal_factor = total_signal_factor * edf_range_correction_factor

    raw_EEG = np.array(raw_EEG) * corrected_signal_factor
    raw_EMG = np.array(raw_EMG) * corrected_signal_factor

    # Handle specific artifact file by replacing artifact segments with median of the normal data
    if is_250326_artifact_file:
        artifact_rows = np.flatnonzero(scores["epoch"].between(9058, 9071).to_numpy())

        if len(artifact_rows) > 0:
            raw_artifact_start = int(artifact_rows[0] * epoch_len * fs)
            raw_artifact_end = int((artifact_rows[-1] + 1) * epoch_len * fs)

            raw_reference_mask = np.ones(len(raw_EEG), dtype=bool)
            raw_reference_mask[raw_artifact_start:raw_artifact_end] = False

            raw_EEG[raw_artifact_start:raw_artifact_end] = np.median(raw_EEG[raw_reference_mask])
            raw_EMG[raw_artifact_start:raw_artifact_end] = np.median(raw_EMG[raw_reference_mask])
        
    EEG_sd = np.nanstd(raw_EEG, ddof=1)
    edf.close()

    total_samples = int(duration_min * 60 * fs)
    samples_over_min = np.arange(total_samples) / fs / 60

    samples_per_epoch = int(epoch_len * fs)
    scores_by_sample = np.repeat(scores["score"].values, samples_per_epoch)
    
    print(f"Total channels: {n_channels}")
    print(f"Sampling rate (Hz): {fs}")
    for label, unit in zip(channel_labels, channel_units):
        print(f"{label} units: {unit}")
    print(f"TXT start: {txt_start_datetime}")
    print(f"EDF start: {edf_start_datetime}")
    start_diff_sec = (txt_start_datetime - edf_start_datetime).total_seconds()
    if abs(start_diff_sec) > 0:
        print(f"WARNING: TXT and EDF start times differ by {start_diff_sec:.1f} sec")

    return edf_metadata, raw_EEG, raw_EMG, EEG_sd, fs, scores, scores_over_min_x, duration_min, samples_over_min, scores_by_sample