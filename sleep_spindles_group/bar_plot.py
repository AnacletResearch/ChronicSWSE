import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def bar_plot(summary_df, condition_order, condition_colors, animal_colors, output_path, drugs, single_animal_points, y_variable, title, y_label):

    rng = np.random.default_rng(0)

    # Create an output folder for bar plots and a temporary dataframe
    full_output_path = os.path.join(output_path, "bar_plot")
    os.makedirs(full_output_path, exist_ok=True)
    df = summary_df.copy()

    # Dosing: one panel per drug; non-dosing: single panel
    panel_list = drugs if drugs is not None else [None]
    shared_conditions = {condition_order[0]}

    # Pre-compute per-animal means and group stats once per drug
    drug_data = {}
    for drug in panel_list:
        df_plot         = df[(df["drug"] == drug) | (df["condition"].isin(shared_conditions))].copy() if drug else df.copy()
        per_animal      = df_plot.groupby(["animal", "condition"])[y_variable].mean().reset_index()
        summary         = per_animal.groupby("condition")[y_variable].agg(["mean", "std", "count"])
        summary["sem"]  = summary["std"] / np.sqrt(summary["count"])
        summary         = summary.reindex(condition_order)
        drug_data[drug] = {"df_plot": df_plot, "per_animal": per_animal, "summary": summary}

    if single_animal_points.strip().lower() == "both":
        show_points_options = [True, False]
    elif single_animal_points.strip().lower() == "yes":
        show_points_options = [True]
    elif single_animal_points.strip().lower() == "no":
        show_points_options = [False]
    else:
        raise ValueError("single_animal_points must be 'yes', 'no', or 'both'")

    for show_points in show_points_options:
        fig, axes = plt.subplots(1, len(panel_list), figsize=(6 * len(panel_list), 6), sharey=True)
        if len(panel_list) == 1:
            axes = [axes]

        for graph_idx, drug in enumerate(panel_list):
            ax         = axes[graph_idx]
            per_animal = drug_data[drug]["per_animal"]
            summary    = drug_data[drug]["summary"]

            # Bar plot
            x = np.arange(len(summary))
            bar_colors = [condition_colors[condition] for condition in summary.index]
            ax.bar(x, summary["mean"], yerr=summary["sem"], capsize=5, alpha=0.85, color=bar_colors, edgecolor="black", linewidth=0.6)

            # Individual animal points with jitter
            if show_points:
                for j, condition in enumerate(summary.index):
                    for _, row in per_animal[per_animal["condition"] == condition].iterrows():
                        ax.scatter(x[j] + rng.normal(0, 0.05), row[y_variable], color=animal_colors[str(row["animal"])],
                            edgecolor="black", linewidth=0.5, zorder=3, s=40)

            ax.set_xticks(x)
            ax.set_xticklabels(summary.index.tolist(), rotation=90)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="y", which="both", labelleft=True)
            if drug:
                ax.set_title(drug)
            if graph_idx == 0:
                ax.set_ylabel(y_label)

        if show_points:
            animal_legend = [Line2D([0], [0], marker="o", color="w", label=str(a), markerfacecolor=animal_colors[a],
                markeredgecolor="black", markersize=8) for a in animal_colors]
            fig.legend(handles=animal_legend, loc="center left", bbox_to_anchor=(0.905, 0.5), title="Animal IDs")
            plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        else:
            plt.tight_layout(rect=[0, 0, 1.0, 0.95])

        plt.suptitle(title)
        suffix = "With Points" if show_points else "No Points"
        plt.savefig(os.path.join(full_output_path, f"{title} Bar Plot {suffix}.png"), dpi=300, bbox_inches="tight")
        plt.show()

    # Export CSV: drug, condition, mean, SEM, N, then per animal: value_1, value_2, value_3
    all_animals = sorted({str(animal) for drug in panel_list for animal in drug_data[drug]["df_plot"]["animal"].unique()})

    # Determine the max number of replicates each animal ever has across all drug/condition combos
    max_reps = {}
    for animal in all_animals:
        max_n = 0
        for drug in panel_list:
            df_plot = drug_data[drug]["df_plot"]
            for condition in condition_order:
                cond_rows = df_plot[df_plot["condition"] == condition]
                n = len(cond_rows[cond_rows["animal"] == animal][y_variable].values)
                if n > max_n:
                    max_n = n
        max_reps[animal] = max_n

    # If any animal has more than one replicate, add _2 and _Mean columns for all animals
    animal_cols = []
    for animal in all_animals:
        for rep_idx in range(1, max_reps[animal] + 1):
            animal_cols.append(f"{animal}_{rep_idx}")
        if max_reps[animal] > 1:
            animal_cols.append(f"{animal}_Mean")

    all_rows = []
    for drug in sorted(panel_list, key=lambda d: (d is None, d or "")):
        df_plot = drug_data[drug]["df_plot"]
        summary = drug_data[drug]["summary"]
        for condition in condition_order:
            if condition not in summary.index or pd.isna(summary.loc[condition, "mean"]):
                continue
            row_dict = {"drug": drug if drug is not None else "None",
                        "condition": condition,
                        "mean": round(summary.loc[condition, "mean"], 4),
                        "SEM":  round(summary.loc[condition, "sem"],  4),
                        "N":    int(summary.loc[condition, "count"])}
            cond_rows = df_plot[df_plot["condition"] == condition]
            for animal in all_animals:
                vals = cond_rows[cond_rows["animal"] == animal][y_variable].values
                
                for rep_idx in range(1, max_reps[animal] + 1):
                    row_dict[f"{animal}_{rep_idx}"] = (
                        round(float(vals[rep_idx - 1]), 4)
                        if len(vals) >= rep_idx
                        else float("nan"))

                if max_reps[animal] > 1:
                    row_dict[f"{animal}_Mean"] = (
                        round(float(np.nanmean(vals)), 4)
                        if len(vals) > 0
                        else float("nan"))
                    
            all_rows.append(row_dict)

    export_df = pd.DataFrame(all_rows, columns=["drug", "condition", "mean", "SEM", "N"] + animal_cols)
    export_df = export_df.set_index(["drug", "condition"])
    export_df.to_csv(os.path.join(full_output_path, f"{title} Bar Plot.csv"))

    return summary