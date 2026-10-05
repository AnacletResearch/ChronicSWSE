import numpy as np
import pandas as pd
from bin_grid import bin_grid

def bin_spindles(sleep_wake_df, spindle_df, bin_duration_hr):

    grid = bin_grid(sleep_wake_df, bin_duration_hr)
    id_cols = grid["id_cols"]
    epoch_len = grid["epoch_len"]
    analysis_duration_hr = grid["analysis_duration_hr"]
    epochs_per_bin = grid["epochs_per_bin"]
    analysis_epoch_count = grid["analysis_epoch_count"]
    x_ticks = grid["x_ticks"]
    bin_info = grid["bin_info"]
    complete_grid = grid["complete_grid"]

    # Prepare sleep-wake dataframe
    sleep_wake_cols = sorted(
        [col for col in sleep_wake_df.columns if str(col).startswith("epoch_") and str(col).replace("epoch_", "").isdigit()],
        key=lambda col: int(str(col).replace("epoch_", "")))

    if len(sleep_wake_cols) < analysis_epoch_count:
        raise ValueError(f"Not enough sleep-wake epoch columns. Expected {analysis_epoch_count}, found {len(sleep_wake_cols)}.")
    
    sleep_wake_cols = sleep_wake_cols[:analysis_epoch_count]
    sleep_wake_epoch_idx = {col: i for i, col in enumerate(sleep_wake_cols)}

    # Ensure there are no missing sleep-wake epoch values
    missing_epochs = sleep_wake_df[sleep_wake_cols].isna().sum().sum()
    if missing_epochs > 0:
        raise ValueError(f"Found {missing_epochs} missing sleep-wake epoch values.")

    # Reshape sleep-wake data from wide to long format and re-indexes the epochs to 0 instead of 1
    score_long = sleep_wake_df[id_cols + sleep_wake_cols].melt(
        id_vars=id_cols,
        value_vars=sleep_wake_cols,
        var_name="epoch_col",
        value_name="score")
    score_long["epoch_idx"] = score_long["epoch_col"].map(sleep_wake_epoch_idx)
    score_long = score_long.drop(columns="epoch_col")

    # Filter for SWS epochs and assign them to bins
    score_long["score"] = score_long["score"].astype(str).str.strip()
    sws_epoch_df = score_long[score_long["score"].eq("SWS")].copy()
    sws_epoch_df["graph_bin"] = np.floor(sws_epoch_df["epoch_idx"] / epochs_per_bin).astype(int)

    # Count SWS epochs in each graphing bin
    sws_epoch_counts = (sws_epoch_df.groupby(id_cols + ["graph_bin"], dropna=False)
        .agg(sws_epochs=("epoch_idx", "count")).reset_index())

    # Create working spindle dataframe of SWS spindles and ensure all relevant fields are present
    spindle_work = spindle_df.loc[
        spindle_df["score"].str.strip().eq("SWS"),
        id_cols + ["start", "end", "sampling_frequency", "epoch_len", "score"]].copy()

    if spindle_work.isna().any().any():
        raise ValueError("Missing start, end, sampling_frequency, epoch_len, or score in spindle_df.")

    # Calculates the epoch index and SWS bin for each spindle based on its midpoint (same bin assignment strategy as transitions.py)
    spindle_work["spindle_midpoint"] = spindle_work["start"] + ((spindle_work["end"] - spindle_work["start"]) / 2)
    spindle_work["epoch_idx"] = np.floor(spindle_work["spindle_midpoint"] / (spindle_work["sampling_frequency"] * spindle_work["epoch_len"])).astype(int)
    spindle_work["graph_bin"] = np.floor(spindle_work["epoch_idx"] / epochs_per_bin).astype(int)

    # Calculates SWS spindle counts per graphing bin
    sws_spindle_counts = (spindle_work.groupby(id_cols + ["graph_bin"], dropna=False).size().reset_index(name="sws_spindle_count"))

    # Fills grid with SWS epochs, SWS spindle counts, and SWS minutes
    recording_bin_df = pd.merge(complete_grid, sws_epoch_counts, on=id_cols + ["graph_bin"], how="left")
    recording_bin_df = pd.merge(recording_bin_df, sws_spindle_counts, on=id_cols + ["graph_bin"], how="left")
    recording_bin_df["sws_epochs"] = recording_bin_df["sws_epochs"].fillna(0).astype(int)
    recording_bin_df["sws_spindle_count"] = recording_bin_df["sws_spindle_count"].fillna(0)
    recording_bin_df["sws_minutes"] = recording_bin_df["sws_epochs"] * epoch_len / 60
    recording_bin_df["sws_spindle_per_min"] = np.nan

    # Calculates SWS spindle rate per minute when there is SWS in a graph bin
    valid_sws_minutes = recording_bin_df["sws_minutes"].gt(0)
    recording_bin_df.loc[valid_sws_minutes, "sws_spindle_per_min"] = (
        recording_bin_df.loc[valid_sws_minutes, "sws_spindle_count"] / recording_bin_df.loc[valid_sws_minutes, "sws_minutes"])

    # Do not use graph bins with no SWS for statistical analysis of SWS spindle rates
    recording_bin_df["used_for_stats"] = recording_bin_df["sws_epochs"].gt(0)

    # Package the binning output in the schema shared by plot_sws_binned_metrics
    return {
        "recording_bin_df": recording_bin_df,
        "bin_info": bin_info,
        "analysis_duration_hr": analysis_duration_hr,
        "bin_duration_hr": bin_duration_hr,
        "x_ticks": x_ticks,
        "value_col": "sws_spindle_per_min",
        "y_label": "SWS Spindle Rate\n(per min of SWS)",
        "file_tag": "SWS Spindles Per Min"}