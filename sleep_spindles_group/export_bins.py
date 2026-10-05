import os
import numpy as np
import pandas as pd

def export_bins(binned_metrics, output_path, condition_order, condition_colors, drugs, control_condition, pooled_conditions,
    control_short_label, pool_label, pool_short_label, control_color, pooled_conditions_color, graph_mode):

    # All supplied metrics must share the same bin grid so their rows line up on one figure
    bin_duration_hr = binned_metrics[0]["bin_duration_hr"]
    analysis_duration_hr = binned_metrics[0]["analysis_duration_hr"]
    x_ticks = binned_metrics[0]["x_ticks"]
    if any(metric["bin_duration_hr"] != bin_duration_hr or metric["analysis_duration_hr"] != analysis_duration_hr for metric in binned_metrics):
        raise ValueError("All binned metrics passed to export_bins must share the same bin_duration_hr and analysis_duration_hr.")

    # Prepare output directory
    save_dir = os.path.join(output_path, "sws_binned_metrics")
    os.makedirs(save_dir, exist_ok=True)

    # Only keep graphing conditions that are present in at least one supplied metric's data
    present_conditions = set()
    for metric in binned_metrics:
        present_conditions.update(pd.Series(metric["recording_bin_df"]["condition"]).unique())
    condition_order = [value for value in condition_order if value in present_conditions]

    # If pooled conditions are provided and we are not graphing by condition, then prepare to pool the conditions together
    pool_lookup = {}
    if pooled_conditions and graph_mode != "conditions":
        pool_lookup = {condition: pool_label for condition in pooled_conditions}

    pool_mode = "condition_pools" if pool_lookup else "individual"

    # Prepares appropriate graphing colors for conditions and animals
    condition_colors = condition_colors.copy()
    condition_colors[control_condition] = control_color
    if pool_lookup:
        condition_colors[pool_label] = pooled_conditions_color

    if drugs is None:
        summary_drugs = [None]
    else:
        summary_drugs = list(drugs)

    # Build per-animal/per-condition summary statistics independently for each supplied metric
    metric_results = []
    for metric in binned_metrics:
        recording_bin_df = metric["recording_bin_df"]
        bin_info = metric["bin_info"]
        value_col = metric["value_col"]
        value_prefix = metric.get("value_prefix", value_col)

        animal_order = sorted(recording_bin_df["animal"].dropna().unique())
        value_animal_cols = [f"{value_prefix}_{animal}" for animal in animal_order]

        all_summary = []
        all_per_animal = []
        all_point_recordings = []
        plot_condition_orders = {}

        for drug in summary_drugs:
            drug_label = drug if drug is not None else "None"
            control_drug_label = "Control Jelly" if control_condition == "Control Admin" else drug_label
            shared_conditions = {control_condition}

            # When multiple drugs are present, separate the data by drug
            if drug is None:
                drug_mask = pd.Series(True, index=recording_bin_df.index)
            else:
                drug_mask = recording_bin_df["drug"].fillna("").astype(str).eq(drug)

            plot_df = recording_bin_df[recording_bin_df["condition"].isin(shared_conditions) | drug_mask].copy()
            plot_df = plot_df[plot_df["used_for_stats"]].copy()
            plot_df = plot_df.rename(columns={value_col: "metric_value"})

            per_condition_animal = (plot_df.groupby(["condition", "animal", "graph_bin"], dropna=False)
                .agg(metric_value=("metric_value", "mean"), recording_bin_count=("metric_value", "count"))
                .reset_index().rename(columns={"condition": "source_condition"}))

            # Performs data pooling across specified conditions
            if pool_lookup:
                per_condition_animal["condition"] = per_condition_animal["source_condition"].map(pool_lookup).fillna(per_condition_animal["source_condition"])
            else:
                per_condition_animal["condition"] = per_condition_animal["source_condition"]

            # Create data frame for showing which recordings contribute to each plotted point
            point_recordings = plot_df.copy()
            point_recordings["source_condition"] = point_recordings["condition"]
            point_recordings["condition"] = (point_recordings["source_condition"].map(pool_lookup).fillna(point_recordings["source_condition"])
                if pool_lookup else point_recordings["source_condition"])
            point_recordings["plot_drug"] = drug_label
            point_recordings["drug"] = np.where(point_recordings["condition"].eq(control_condition), control_drug_label, drug_label)
            point_recordings["recording"] = point_recordings["run_date"].astype(str) + " " + point_recordings["run_info"].astype(str)

            point_recordings = point_recordings.groupby(["condition", "drug", "plot_drug", "animal", "graph_bin"], dropna=False).agg(
                days_combined=("run_date", lambda x: "; ".join(sorted(x.dropna().astype(str).unique()))),
                recordings_combined=("recording", lambda x: "; ".join(sorted(x.dropna().astype(str).unique()))),
                source_conditions_combined=("source_condition", lambda x: "; ".join(sorted(x.dropna().astype(str).unique()))),
                recording_bin_count=("recording", "count")).reset_index()
            point_recordings = pd.merge(point_recordings, bin_info, on="graph_bin", how="left")
            all_point_recordings.append(point_recordings)

            # Create per-animal summary for each condition and graph bin
            per_animal = (per_condition_animal.groupby(["condition", "animal", "graph_bin"], dropna=False)
                .agg(metric_value=("metric_value", "mean"), recording_bin_count=("recording_bin_count", "sum"), source_condition_count=("source_condition", "nunique"))
                .reset_index())
            per_animal["plot_drug"] = drug_label
            per_animal["drug"] = np.where(per_animal["condition"].eq(control_condition), control_drug_label, drug_label)
            per_animal = pd.merge(per_animal, bin_info, on="graph_bin", how="left")
            all_per_animal.append(per_animal)

            # Pivot per-animal summary to have one column per animal for plotting
            value_by_animal = (per_animal.pivot_table(
                    index=["condition", "graph_bin"],
                    columns="animal",
                    values="metric_value",
                    aggfunc="mean")
                .reindex(columns=animal_order)
                .rename(columns=lambda animal: f"{value_prefix}_{animal}")
                .reset_index())

            # Create summary statistics for each condition and graph bin
            summary = (per_animal.groupby(["condition", "graph_bin"], dropna=False)
                .agg(
                    metric_mean=("metric_value", "mean"),
                    metric_SD=("metric_value", "std"),
                    metric_N=("animal", "count"),
                    recording_bin_count=("recording_bin_count", "sum"))
                .reset_index())

            summary["metric_SEM"] = summary["metric_SD"] / np.sqrt(summary["metric_N"])
            summary["plot_drug"] = drug_label
            summary["drug"] = np.where(summary["condition"].eq(control_condition), control_drug_label, drug_label)
            summary["pool_mode"] = pool_mode
            summary = pd.merge(summary, bin_info, on="graph_bin", how="left")
            summary = pd.merge(summary, value_by_animal, on=["condition", "graph_bin"], how="left")
            summary = summary.rename(columns={
                "metric_mean": f"{value_prefix}_mean",
                "metric_SD": f"{value_prefix}_SD",
                "metric_N": f"{value_prefix}_N",
                "metric_SEM": f"{value_prefix}_SEM"})
            summary = summary[
                ["condition", "drug", "plot_drug", "graph_bin", "graph_bin_label", "analysis_bin_mid_hr",
                f"{value_prefix}_mean", f"{value_prefix}_SD", f"{value_prefix}_N", f"{value_prefix}_SEM", "recording_bin_count"]
                + value_animal_cols
                + ["pool_mode"]]
            all_summary.append(summary)

            present_plot_conditions = set(summary["condition"])
            plot_condition_order = []
            for condition in condition_order:
                plot_condition = pool_lookup.get(condition, condition)
                if plot_condition in present_plot_conditions and plot_condition not in plot_condition_order:
                    plot_condition_order.append(plot_condition)
            plot_condition_orders[drug_label] = plot_condition_order

        metric_summary_df = pd.concat(all_summary, ignore_index=True)
        metric_per_animal_df = pd.concat(all_per_animal, ignore_index=True)
        metric_point_recordings_df = pd.concat(all_point_recordings, ignore_index=True)

        metric_results.append({
            "value_prefix": value_prefix,
            "y_label": metric["y_label"],
            "file_tag": metric["file_tag"],
            "summary_df": metric_summary_df,
            "per_animal_df": metric_per_animal_df,
            "point_recordings_df": metric_point_recordings_df,
            "plot_condition_orders": plot_condition_orders})

    # Save one summary CSV and one plot-point-recordings CSV per supplied metric
    summary_by_tag = {}
    for metric_result in metric_results:
        file_tag = metric_result["file_tag"]

        csv_summary_df = metric_result["summary_df"].copy()
        if control_condition == "Control Admin":
            duplicate_control_rows = (
                csv_summary_df["condition"].eq(control_condition)
                & csv_summary_df.duplicated(subset=["condition", "drug", "graph_bin"], keep="first"))
            csv_summary_df = csv_summary_df[~duplicate_control_rows].copy()
        csv_summary_df = csv_summary_df.drop(columns=["plot_drug", "analysis_bin_mid_hr", "pool_mode"], errors="ignore")
        csv_summary_df.to_csv(os.path.join(save_dir, f"{file_tag} {graph_mode} {bin_duration_hr:g} Hr Bins Summary.csv"), index=False)

        point_recordings_csv = os.path.join(save_dir, f"{file_tag} {graph_mode} {bin_duration_hr:g} Hr Bins Plot Point Recordings.csv")
        metric_result["point_recordings_df"].to_csv(point_recordings_csv, index=False)

        summary_by_tag[file_tag] = metric_result["summary_df"]

    # Bundle everything plot_bins needs so it never has to recompute statistics
    return {
        "metric_results": metric_results,
        "condition_order": condition_order,
        "condition_colors": condition_colors,
        "summary_drugs": summary_drugs,
        "graph_mode": graph_mode,
        "analysis_duration_hr": analysis_duration_hr,
        "bin_duration_hr": bin_duration_hr,
        "x_ticks": x_ticks,
        "control_condition": control_condition,
        "control_short_label": control_short_label,
        "pool_label": pool_label,
        "pool_short_label": pool_short_label}
