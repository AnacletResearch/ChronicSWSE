import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def transitions(active_sleep_wake_df, active_spindle_df, active_order, transition_window_sec, scores_color_map, transition_types,
    transitions_color_map, output_path, control_condition, control_short_label, pool_label, pooled_conditions, group_by_drug, SWS_transitions_only):

    full_output_path = os.path.join(output_path, "transitions")
    os.makedirs(full_output_path, exist_ok=True)
    
    SWS_transitions_only = bool(SWS_transitions_only)
    plotted_transition_types = [t for t in transition_types if t.startswith("SWS>")] if SWS_transitions_only else list(transition_types)
    SWS_transitions_colors = {"SWS>Wake": scores_color_map["Wake"], "SWS>REMS": scores_color_map["REMS"]}

    epoch_lens = pd.to_numeric(active_sleep_wake_df["epoch_len"], errors="coerce").dropna().unique()
    if len(epoch_lens) != 1:
        raise ValueError(f"transitions_line currently requires one epoch_len per plot, found: {epoch_lens}")

    epoch_len = float(epoch_lens[0])
    one_sided_window_epochs = int(round(transition_window_sec / epoch_len))
    bin_centers_sec = (np.arange(-one_sided_window_epochs, one_sided_window_epochs) + 0.5) * epoch_len

    # Melt active_sleep_wake_df to long format
    epoch_cols = [col for col in active_sleep_wake_df.columns if re.match(r'^epoch_\d+$', col)]
    epoch_cols = [col for _, col in sorted((int(re.search(r'\d+', col).group()), col) for col in epoch_cols)]
    sleep_wake_long = active_sleep_wake_df[["animal", "run_info", "condition", "drug"] + epoch_cols].melt(id_vars=["animal", "run_info", "condition", "drug"], value_vars=epoch_cols, var_name="epoch_col", value_name="score")
    sleep_wake_long["epoch_num"] = sleep_wake_long["epoch_col"].str.extract(r'(\d+)').astype(int) - 1
    sleep_wake_long = sleep_wake_long.drop(columns=["epoch_col"])

    # Spindle counts per (animal, run_info, epoch_num), using the midpoint of each spindle event.
    for col in ["start", "end"]:
        if col not in active_spindle_df.columns:
            raise ValueError(f"active_spindle_df is missing required column: {col}")
    spindle_df = active_spindle_df.copy()
    spindle_df["start"] = pd.to_numeric(spindle_df["start"], errors="coerce")
    spindle_df["end"] = pd.to_numeric(spindle_df["end"], errors="coerce")
    spindle_df = spindle_df.dropna(subset=["start", "end"])
    spindle_df["spindle_midpoint"] = spindle_df["start"] + ((spindle_df["end"] - spindle_df["start"]) / 2)
    spindle_df["epoch_num"] = (spindle_df["spindle_midpoint"] / spindle_df["sampling_frequency"] / spindle_df["epoch_len"]).astype(int)
    spindle_counts = spindle_df.groupby(["animal", "run_info", "epoch_num"]).size().reset_index(name="n_spindles")

    # Prepare data structures
    animal_traces  = {}
    group_key_meta = {}

    # Loop for each recording (animal + run_info) and condition
    for (condition, drug, animal, run_info), subset in sleep_wake_long.groupby(["condition", "drug", "animal", "run_info"], dropna=False):
        recording_spindles     = spindle_counts[(spindle_counts["animal"] == animal) & (spindle_counts["run_info"] == run_info)]
        epoch_to_spindle_count = {row.epoch_num: row.n_spindles for row in recording_spindles.itertuples(index=False)}
        drug_label = str(drug).strip() if pd.notna(drug) else "Control"
        group_key = (condition, drug_label)
        group_key_meta[group_key] = {"condition": condition, "drug": drug_label}

        recording_sorted = subset.sort_values("epoch_num")
        epochs_arr = recording_sorted["epoch_num"].values
        scores_arr = recording_sorted["score"].values
        epoch_scores = dict(zip(epochs_arr, scores_arr))

        # Transition traces
        for i in range(1, len(epochs_arr)):
            pre_score, post_score = scores_arr[i - 1], scores_arr[i]
            if pre_score == post_score:
                continue

            transition_type = f"{pre_score}>{post_score}"
            if transition_type not in plotted_transition_types:
                continue
            transition_epoch = epochs_arr[i]
            peri_event_trace = np.full(2 * one_sided_window_epochs, np.nan)

            # Finds the actual window of stable pre- and post-transition scores, which may be smaller than the nominal window
            pre_window_start = -one_sided_window_epochs
            for offset in range(-1, -one_sided_window_epochs - 1, -1):
                if epoch_scores.get(transition_epoch + offset) != pre_score:
                    pre_window_start = offset + 1
                    break

            post_window_end = one_sided_window_epochs
            for offset in range(0, one_sided_window_epochs):
                if epoch_scores.get(transition_epoch + offset) != post_score:
                    post_window_end = offset
                    break

            for offset in range(pre_window_start, post_window_end):
                peri_event_trace[offset + one_sided_window_epochs] = epoch_to_spindle_count.get(transition_epoch + offset, 0)

            animal_traces.setdefault(group_key, {}).setdefault(transition_type, {}).setdefault(animal, []).append(peri_event_trace)

    # Plot groups can be condition-based (default) or drug-based (requested grouped output).
    group_specs = []

    control_conditions = {control_condition}
    pooled_conditions = {condition for condition in pooled_conditions if condition in active_order}

    if group_by_drug and active_spindle_df["drug"].notna().any():
        group_specs.append(("Control", {"conditions": control_conditions, "drugs": None}))
        drug_labels = active_spindle_df["drug"].dropna().astype(str).sort_values().unique()
        for drug in drug_labels:
            group_specs.append((drug, {"conditions": pooled_conditions, "drugs": {drug}}))
    else:
        control_label = f"{control_short_label} Day"
        group_specs.append((control_label, {"conditions": control_conditions, "drugs": None}))
        group_specs.append((pool_label, {"conditions": pooled_conditions, "drugs": None}))
    
    plot_condition_groups = []
    for group_label, spec in group_specs:
        condition_set = spec.get("conditions")
        drug_set = spec.get("drugs")
        group_keys = []
        for key, meta in group_key_meta.items():
            if condition_set is not None and meta["condition"] not in condition_set:
                continue
            if drug_set is not None and meta["drug"] not in drug_set:
                continue
            group_keys.append(key)
        if group_keys:
            plot_condition_groups.append((group_label, group_keys))
    if not plot_condition_groups:
        raise ValueError("No valid grouped data found for transitions_line")

    # X-axis limits derived from window parameters and define global y-max as zero to start
    x_min_sec = -one_sided_window_epochs * epoch_len
    x_max_sec = one_sided_window_epochs * epoch_len
    global_ymax = 0

    # Animal-averaged line contributions
    for _, condition_group in plot_condition_groups:
        for transition_type in plotted_transition_types:
            grouped_animal_traces = {}
            for group_key in condition_group:
                for animal, trace_list in animal_traces.get(group_key, {}).get(transition_type, {}).items():
                    grouped_animal_traces.setdefault(animal, []).extend(trace_list)
            per_animal_means = [np.nanmean(np.array(animal_trace_list), axis=0) for animal_trace_list in grouped_animal_traces.values()]
            if per_animal_means:
                traces_array      = np.array(per_animal_means)
                mean_rates        = np.nanmean(traces_array, axis=0)
                n_valid_per_bin   = np.sum(~np.isnan(traces_array), axis=0)
                sem_rates         = np.where(
                    n_valid_per_bin > 1,
                    np.nanstd(traces_array, axis=0, ddof=1) / np.sqrt(n_valid_per_bin),
                    np.nan)
                global_ymax = max(global_ymax, np.nanmax(mean_rates + np.where(np.isnan(sem_rates), 0, sem_rates)))

    y_max = global_ymax * 1.1
    time_bin_summary_rows = []

    # Produce one animal-averaged figure per condition
    for condition_label, condition_group in plot_condition_groups:
        condition_file = re.sub(r"[^A-Za-z0-9_. -]+", "_", str(condition_label))

        # Average per animal first, then mean +/- SEM across animals
        fig, ax_line = plt.subplots(1, 1, figsize=(3.25, 2.50))
        for transition_type in plotted_transition_types:
            per_animal_mean_traces = {}
            grouped_animal_traces = {}
            for group_key in condition_group:
                for animal, trace_list in animal_traces.get(group_key, {}).get(transition_type, {}).items():
                    grouped_animal_traces.setdefault(animal, []).extend(trace_list)
            for animal, animal_trace_list in grouped_animal_traces.items():
                per_animal_mean_traces[animal] = np.nanmean(np.array(animal_trace_list), axis=0)
            if not per_animal_mean_traces:
                continue
            per_animal_means = list(per_animal_mean_traces.values())
            traces_array    = np.array(per_animal_means)
            mean_rates      = np.nanmean(traces_array, axis=0)
            n_valid_per_bin = np.sum(~np.isnan(traces_array), axis=0)
            sd_rates        = np.where(n_valid_per_bin > 1, np.nanstd(traces_array, axis=0, ddof=1), np.nan)
            sem_rates       = np.where(n_valid_per_bin > 1, sd_rates / np.sqrt(n_valid_per_bin), np.nan)
            for bin_idx, time_sec in enumerate(bin_centers_sec):
                summary_row = {
                    "condition": condition_label,
                    "transition_type": transition_type,
                    "transition_label": transition_type.replace(">", "→"),
                    "bin_index": bin_idx,
                    "time_sec": float(time_sec),
                    "Mean": float(mean_rates[bin_idx]) if np.isfinite(mean_rates[bin_idx]) else np.nan,
                    "SD": float(sd_rates[bin_idx]) if np.isfinite(sd_rates[bin_idx]) else np.nan,
                    "N": int(n_valid_per_bin[bin_idx])}
                for animal, animal_mean_trace in per_animal_mean_traces.items():
                    animal_value = animal_mean_trace[bin_idx]
                    summary_row[str(animal)] = float(animal_value) if np.isfinite(animal_value) else np.nan
                time_bin_summary_rows.append(summary_row)
            line_color = SWS_transitions_colors[transition_type] if SWS_transitions_only else transitions_color_map[transition_type]
            ax_line.plot(bin_centers_sec, mean_rates, color=line_color, linewidth=2, label=transition_type.replace(">", "→"))
            ax_line.fill_between(bin_centers_sec, mean_rates - sem_rates, mean_rates + sem_rates, color=line_color, alpha=0.2)

        ax_line.axvline(0, color="black", linewidth=1.2, linestyle="--", zorder=5)
        ax_line.set_xlabel("Time Relative to Transition (s)", fontsize=10)
        ax_line.set_ylabel(f"Spindles/Epoch ({epoch_len:g} s)", fontsize=10)
        tick_positions = np.arange(x_min_sec, x_max_sec + 1, 10)
        tick_labels = [str(int(t)) if t % 30 == 0 else '' for t in tick_positions]
        ax_line.set_xlim(x_min_sec, x_max_sec)
        ax_line.set_xticks(tick_positions)
        ax_line.set_xticklabels(tick_labels, fontsize=9)
        ax_line.tick_params(axis="y", labelsize=9)
        ax_line.set_ylim(0, y_max)
        ax_line.set_title(f"{condition_label} Transition Spindles", fontsize=12)
        ax_line.spines["top"].set_visible(False); ax_line.spines["right"].set_visible(False)
        ax_line.legend(loc="upper right", bbox_to_anchor=(1.02, 1), borderaxespad=0, framealpha=0.9, fontsize=9, handlelength=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(full_output_path, f"Peri-Transitions Animal Avg {condition_file}.png"), dpi=300, bbox_inches="tight")
        plt.show()

    if time_bin_summary_rows:
        summary_df = pd.DataFrame(time_bin_summary_rows)
        summary_columns = ["condition", "transition_type", "transition_label", "bin_index", "time_sec", "Mean", "SD", "N"]
        animal_columns = [col for col in summary_df.columns if col not in summary_columns]
        summary_df = summary_df[summary_columns + animal_columns]
        summary_df.to_csv(os.path.join(full_output_path, "Peri-Transitions Animal Avg Time Bin Summary.csv"), index=False)
