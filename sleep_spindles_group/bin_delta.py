import numpy as np
import pandas as pd
from bin_grid import bin_grid

def bin_delta(sleep_wake_df, power_df, bin_duration_hr):

    grid = bin_grid(sleep_wake_df, bin_duration_hr)
    id_cols = grid["id_cols"]
    analysis_duration_hr = grid["analysis_duration_hr"]
    epochs_per_bin = grid["epochs_per_bin"]
    bin_count = grid["bin_count"]
    analysis_epoch_count = grid["analysis_epoch_count"]
    x_ticks = grid["x_ticks"]
    bin_info = grid["bin_info"]
    complete_grid = grid["complete_grid"]

    # Prepare power and sleep-wake dataframes
    norm_delta_cols = sorted(
        [col for col in power_df.columns if str(col).startswith("norm_delta_") and str(col)[len("norm_delta_"):].isdigit()],
        key=lambda col: int(str(col)[len("norm_delta_"):]))

    sleep_wake_cols = sorted(
        [col for col in sleep_wake_df.columns if str(col).startswith("epoch_") and str(col).replace("epoch_", "").isdigit()],
        key=lambda col: int(str(col).replace("epoch_", "")))

    if len(norm_delta_cols) < analysis_epoch_count or len(sleep_wake_cols) < analysis_epoch_count:
        raise ValueError(f"Not enough norm_delta/sleep-wake epoch columns. Expected {analysis_epoch_count}, "
            f"found {len(norm_delta_cols)} norm_delta and {len(sleep_wake_cols)} sleep-wake columns.")
    
    norm_delta_cols = norm_delta_cols[:analysis_epoch_count]
    sleep_wake_cols = sleep_wake_cols[:analysis_epoch_count]
    norm_delta_epoch_idx = {col: i for i, col in enumerate(norm_delta_cols)}
    sleep_wake_epoch_idx = {col: i for i, col in enumerate(sleep_wake_cols)}

    # Reshape power and sleep-wake data from wide to long format and re-indexes the epochs to 0 instead of 1
    power_long = power_df[id_cols + norm_delta_cols].melt(
        id_vars=id_cols,
        value_vars=norm_delta_cols,
        var_name="epoch_col",
        value_name="norm_delta")
    power_long["epoch_idx"] = power_long["epoch_col"].map(norm_delta_epoch_idx)
    power_long["norm_delta"] = pd.to_numeric(power_long["norm_delta"])
    power_long = power_long.drop(columns="epoch_col")

    score_long = sleep_wake_df[id_cols + sleep_wake_cols].melt(
        id_vars=id_cols,
        value_vars=sleep_wake_cols,
        var_name="epoch_col",
        value_name="score")
    score_long["epoch_idx"] = score_long["epoch_col"].map(sleep_wake_epoch_idx)
    score_long["score"] = score_long["score"].astype(str).str.strip()
    score_long = score_long.drop(columns="epoch_col")

    # Merge power and sleep-wake epochs together and convert normalizeddelta power from a decimal to a percentage
    merge_keys = id_cols + ["epoch_idx"]
    all_epoch_df = pd.merge(power_long[merge_keys + ["norm_delta"]], score_long[merge_keys + ["score"]], on=merge_keys, how="inner")
    all_epoch_df = all_epoch_df.dropna(subset=["norm_delta", "score"])
    all_epoch_df["norm_delta_pct"] = all_epoch_df["norm_delta"] * 100

    # Filter for SWS epochs and assign them to bins
    sws_epoch_df = all_epoch_df[all_epoch_df["score"].eq("SWS")].copy()
    sws_epoch_df["graph_bin"] = np.floor(sws_epoch_df["epoch_idx"] / epochs_per_bin).astype(int)
    outside_sws_epochs = sws_epoch_df["graph_bin"].ge(bin_count).sum()
    
    print(f"{outside_sws_epochs} SWS epochs were outside the analysis range and excluded.")
    sws_epoch_df = sws_epoch_df[sws_epoch_df["graph_bin"].lt(bin_count)].copy()

    # Calculates mean normalized SWS delta power and SWS epoch counts per graphing bin
    recording_bins = (sws_epoch_df.groupby(id_cols + ["graph_bin"], dropna=False)
        .agg(norm_delta=("norm_delta_pct", "mean"), sws_epochs=("epoch_idx", "count")).reset_index())

    # Count all epochs per graphing bin, regardless of score, to confirm every bin is fully represented
    all_epoch_df["graph_bin"] = np.floor(all_epoch_df["epoch_idx"] / epochs_per_bin).astype(int)
    all_epoch_df = all_epoch_df[all_epoch_df["graph_bin"].lt(bin_count)].copy()
    all_bin_counts = (all_epoch_df.groupby(id_cols + ["graph_bin"], dropna=False).agg(all_epochs=("epoch_idx", "count")).reset_index())

    # Fills grid with normalized SWS delta power, SWS epoch counts, and all-epoch counts
    recording_bin_df = pd.merge(complete_grid, recording_bins, on=id_cols + ["graph_bin"], how="left")
    recording_bin_df = pd.merge(recording_bin_df, all_bin_counts, on=id_cols + ["graph_bin"], how="left")
    recording_bin_df["sws_epochs"] = recording_bin_df["sws_epochs"].fillna(0).astype(int)
    recording_bin_df["all_epochs"] = recording_bin_df["all_epochs"].fillna(0).astype(int)
    recording_bin_df["has_full_bin"] = recording_bin_df["all_epochs"].ge(epochs_per_bin)

    # Raise an error if any graphing bins are missing epochs
    incomplete_bins = recording_bin_df[~recording_bin_df["has_full_bin"]].copy()
    if not incomplete_bins.empty:
        incomplete_summary = incomplete_bins[id_cols + ["graph_bin", "graph_bin_label", "all_epochs"]].drop_duplicates()
        print(incomplete_summary.sort_values(id_cols + ["graph_bin"]).to_string(index=False))
        raise ValueError(f"{len(incomplete_summary)} graphing bins do not have the full bin. Expected {epochs_per_bin} epochs per bin.")

    # Do no use graph bins with no SWS for statistical analysis of SWS delta power
    recording_bin_df["used_for_stats"] = recording_bin_df["has_full_bin"] & recording_bin_df["sws_epochs"].gt(0)

    # Package the binning output in the schema shared by plot_sws_binned_metrics
    return {
        "recording_bin_df": recording_bin_df,
        "bin_info": bin_info,
        "analysis_duration_hr": analysis_duration_hr,
        "bin_duration_hr": bin_duration_hr,
        "x_ticks": x_ticks,
        "value_col": "norm_delta",
        "y_label": "SWS Normalized\nDelta Power (%)",
        "file_tag": "SWS Delta Power"}