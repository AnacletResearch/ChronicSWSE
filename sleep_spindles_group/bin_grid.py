import numpy as np
import pandas as pd

def bin_grid(sleep_wake_df, bin_duration_hr):

    id_cols = ["run_date", "run_info", "animal"]

    # Make sure that all recordings have the same analysis duration and epoch length
    durations = sorted(sleep_wake_df["analysis_duration_hr"].dropna().unique())
    if len(durations) != 1:
        raise ValueError(f"All recordings must have the same analysis duration. Found durations in hours: {durations}")

    epoch_lens = sorted(sleep_wake_df["epoch_len"].dropna().unique())
    if len(epoch_lens) != 1:
        raise ValueError(f"All recordings must have the same epoch_len. Found epoch lengths: {epoch_lens}")

    # Define epoch length, analysis duration, and epochs per bin
    epoch_len = epoch_lens[0]
    analysis_duration_hr = durations[0]
    epochs_per_bin = (bin_duration_hr * 3600) / epoch_len
    
    # Ensure epochs per min is a whole number and then convert to integer
    if not np.isclose(epochs_per_bin, round(epochs_per_bin)):
        raise ValueError(f"bin_duration_hr={bin_duration_hr} does not correspond to a whole number of epochs.")
    epochs_per_bin = int(round(epochs_per_bin))

    # Ensure that the analysis duration contains a whole number of graphing bins and then convert to integer
    bin_count = analysis_duration_hr / bin_duration_hr
    if not np.isclose(bin_count, round(bin_count)):
        raise ValueError(f"analysis_duration_hr={analysis_duration_hr} must contain a whole number of {bin_duration_hr:g}-hour bins.")
    bin_count = int(round(bin_count))

    # Calculate total number of analysis epochs and x-tick locations
    analysis_epoch_count = int(epochs_per_bin * bin_count)
    x_ticks = np.arange(1, analysis_duration_hr + 0.001, bin_duration_hr)

    # Creates the complete grid of recording conditions and graphing bins
    metadata_cols = ["condition", "drug"]
    recordings = sleep_wake_df[id_cols + metadata_cols].drop_duplicates().copy()
    bin_info = pd.DataFrame({"graph_bin": np.arange(bin_count, dtype=int)})
    bin_info["analysis_bin_start_hr"] = bin_info["graph_bin"] * bin_duration_hr
    bin_info["analysis_bin_end_hr"] = (bin_info["graph_bin"] + 1) * bin_duration_hr
    bin_info["analysis_bin_mid_hr"] = (bin_info["analysis_bin_start_hr"] + bin_info["analysis_bin_end_hr"]) / 2
    bin_info["graph_bin_label"] = [f"{start:g}-{end:g} hr" for start, end in zip(bin_info["analysis_bin_start_hr"], bin_info["analysis_bin_end_hr"])]
    complete_grid = recordings.assign(_merge_key=1).merge(bin_info.assign(_merge_key=1), on="_merge_key").drop(columns="_merge_key")

    return {
        "id_cols": id_cols,
        "epoch_len": epoch_len,
        "analysis_duration_hr": analysis_duration_hr,
        "epochs_per_bin": epochs_per_bin,
        "bin_count": bin_count,
        "analysis_epoch_count": analysis_epoch_count,
        "x_ticks": x_ticks,
        "bin_info": bin_info,
        "complete_grid": complete_grid}
