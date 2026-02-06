import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection

# --- CONFIGURATION ---
RESULTS_DIR = "results"
EXPORT_DIR = "plots/export"

# Visual Config
EXP_CONFIG = {
    "Exp1_Gradient_Baseline":   {"label": "Gradient (Baseline)", "color": "#D62728", "style": "-", "hatch": "//"},
    "Exp2_Gradient_Restart":    {"label": "Gradient + Restart",  "color": "#9467BD", "style": "-", "hatch": ""},      
    "Exp3_EMA_Baseline":        {"label": "EMA",                 "color": "#1F77B4", "style": "-", "hatch": "//"}, 
    "Exp4_EMA_Restart":         {"label": "EMA + Restart",       "color": "#FF7F0E", "style": "-", "hatch": ""},      
}

# This list defines the logical loop order for processing data
PLOT_ORDER = [
    "Exp1_Gradient_Baseline", 
    "Exp2_Gradient_Restart", 
    "Exp3_EMA_Baseline", 
    "Exp4_EMA_Restart"
]

METRICS = {
    "usage": {
        "train_key": "history_usage",
        "val_key": "val_usage",
        "ylabel": "Codebook Usage Percentage",
        "title": "Codebook Usage",
        "ylim": (-5, 105),
        "yscale": "linear"
    },
    "recon": {
        "train_key": "history_recon_error",
        "val_key": "val_recon_error",
        "ylabel": "Reconstruction Error (MSE)",
        "title": "Reconstruction Error",
        "ylim": None,
        "yscale": "log"
    },
    "perplexity": {
        "train_key": "history_perplexity",
        "val_key": "val_perplexity",
        "ylabel": "Perplexity",
        "title": "Codebook Perplexity",
        "ylim": None, 
        "yscale": "linear"
    }
}

def smooth_curve(data, window_size=100):
    if len(data) < window_size: return data
    return pd.Series(data).rolling(window=window_size, min_periods=1).mean().values

def load_data():
    data = {}
    if not os.path.exists(RESULTS_DIR): return data
    datasets = [d for d in os.listdir(RESULTS_DIR) if os.path.isdir(os.path.join(RESULTS_DIR, d))]
    
    for dataset in datasets:
        data[dataset] = {}
        dataset_path = os.path.join(RESULTS_DIR, dataset)
        experiments = [e for e in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, e))]
        
        for exp in experiments:
            if exp not in EXP_CONFIG: continue
            
            data[dataset][exp] = {
                "train": {m: [] for m in METRICS},
                "val":   {m: [] for m in METRICS},
                "val_steps": []
            }
            
            json_files = glob.glob(os.path.join(dataset_path, exp, "*.json"))
            for js_file in json_files:
                with open(js_file, 'r') as f:
                    content = json.load(f)
                    results = content["results"]
                
                for metric, info in METRICS.items():
                    if info["train_key"] in results:
                        data[dataset][exp]["train"][metric].append(results[info["train_key"]])
                
                if "val_steps" in results:
                    data[dataset][exp]["val_steps"].append(results["val_steps"])
                    for metric, info in METRICS.items():
                        if info["val_key"] in results:
                            data[dataset][exp]["val"][metric].append(results[info["val_key"]])

            for metric in METRICS:
                arrs = data[dataset][exp]["train"][metric]
                if len(arrs) > 0:
                    min_len = min(len(x) for x in arrs)
                    data[dataset][exp]["train"][metric] = np.array([x[:min_len] for x in arrs])
                else:
                    data[dataset][exp]["train"][metric] = np.array([])
            
            val_steps_arrs = data[dataset][exp]["val_steps"]
            if len(val_steps_arrs) > 0:
                min_len_val = min(len(x) for x in val_steps_arrs)
                data[dataset][exp]["val_steps"] = np.array(val_steps_arrs[0][:min_len_val])
                for metric in METRICS:
                    arrs = data[dataset][exp]["val"][metric]
                    if len(arrs) > 0:
                        data[dataset][exp]["val"][metric] = np.array([x[:min_len_val] for x in arrs])
                    else:
                        data[dataset][exp]["val"][metric] = np.array([])
            else:
                data[dataset][exp]["val_steps"] = np.array([])
                for metric in METRICS:
                    data[dataset][exp]["val"][metric] = np.array([])
    return data

def plot_single_curve(ax, exp_name, runs, x_axis=None, linestyle=None, label_suffix="", alpha_fill=0.1, smooth=False, window=100):
    if runs.size == 0: return
    if smooth:
        runs = np.array([smooth_curve(run, window_size=window) for run in runs])

    mean_curve = np.mean(runs, axis=0)
    std_curve = np.std(runs, axis=0)
    steps = x_axis if x_axis is not None else np.arange(len(mean_curve))
    cfg = EXP_CONFIG[exp_name]
    final_style = linestyle if linestyle else cfg["style"]
    
    ax.plot(steps, mean_curve, label=f"{cfg['label']}{label_suffix}", color=cfg["color"], linestyle=final_style, linewidth=2.0)
    ax.fill_between(steps, mean_curve - std_curve, mean_curve + std_curve, color=cfg["color"], alpha=alpha_fill)

def plot_trajectory(ax, exp_name, x_runs, y_runs, limit_steps=None, marker_style=None):
    if x_runs.size == 0 or y_runs.size == 0: return
    x_mean = np.mean(x_runs, axis=0)
    y_mean = np.mean(y_runs, axis=0)
    
    if limit_steps:
        x_mean = x_mean[:limit_steps]
        y_mean = y_mean[:limit_steps]
        
    cfg = EXP_CONFIG[exp_name]
    ax.plot(x_mean, y_mean, label=cfg["label"], color=cfg["color"], linestyle=cfg["style"], linewidth=2.0, alpha=0.8)
    ax.scatter(x_mean[0], y_mean[0], color=cfg["color"], marker=marker_style if marker_style else 'o', s=30) 
    ax.scatter(x_mean[-1], y_mean[-1], color=cfg["color"], marker='x', s=50)

def plot_dual_validation_panel(data, dataset, experiments, exp_keys):
    """
    Creates a side-by-side plot:
    - Left: Codebook utilization over all 20k steps (validation set) as line graph
    - Right: Recon (MSE) vs Perplexity trajectory on validation set with markers at 2k, 5k, 20k steps
    Shared legend, equal coordinate system sizes, no caption.
    """
    MARKER_STEPS = [2000, 5000, 20000]
    MARKER_LABELS = ['2k', '5k', '20k']
    MARKER_STYLES = ['o', 's', 'D']  # circle, square, diamond
    
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Collect legend handles manually (no label= in plot calls to avoid auto-legends)
    legend_handles = []
    
    # === LEFT PLOT: Codebook Usage Line Graph over all steps ===
    for exp in exp_keys:
        usage_data = experiments[exp]["val"]["usage"]
        val_steps = experiments[exp]["val_steps"]
        
        if usage_data.size == 0:
            continue
        
        usage_mean = np.mean(usage_data, axis=0)
        usage_std = np.std(usage_data, axis=0)
        cfg = EXP_CONFIG[exp]
        
        # Plot the usage line (NO label to avoid auto-legend)
        ax_left.plot(val_steps, usage_mean, 
                     color=cfg["color"], linestyle=cfg["style"], 
                     linewidth=2.0, alpha=0.8)
        ax_left.fill_between(val_steps, usage_mean - usage_std, usage_mean + usage_std, 
                             color=cfg["color"], alpha=0.1)
        
        # Create manual legend handle
        handle = plt.Line2D([0], [0], color=cfg["color"], linestyle=cfg["style"], 
                            linewidth=2.0, label=cfg["label"])
        legend_handles.append(handle)
        
        # Add markers at specific steps (2k, 5k, 20k)
        for step, marker_style in zip(MARKER_STEPS, MARKER_STYLES):
            if len(val_steps) > 0:
                step_idx = np.argmin(np.abs(val_steps - step))
                if step_idx < len(usage_mean):
                    ax_left.scatter(val_steps[step_idx], usage_mean[step_idx], 
                                   color=cfg["color"], marker=marker_style, 
                                   s=80, zorder=5, edgecolors='black', linewidths=0.5)
    
    ax_left.set_xlabel("Steps", fontsize=13)
    ax_left.set_ylabel("Codebook Usage (%)", fontsize=13)
    ax_left.set_ylim(-5, 105)
    ax_left.tick_params(axis='both', which='major', labelsize=11)
    ax_left.grid(True, linestyle=':', alpha=0.6)
    
    # === RIGHT PLOT: MSE vs Perplexity Trajectory with Markers ===
    for exp in exp_keys:
        perp_data = experiments[exp]["val"]["perplexity"]
        recon_data = experiments[exp]["val"]["recon"]
        val_steps = experiments[exp]["val_steps"]
        
        if perp_data.size == 0 or recon_data.size == 0:
            continue
        
        perp_mean = np.mean(perp_data, axis=0)
        recon_mean = np.mean(recon_data, axis=0)
        cfg = EXP_CONFIG[exp]
        
        # Plot the trajectory line (NO label to avoid auto-legend)
        ax_right.plot(perp_mean, recon_mean, 
                      color=cfg["color"], linestyle=cfg["style"], 
                      linewidth=2.0, alpha=0.8)
        
        # Add markers at specific steps (2k, 5k, 20k)
        for step, marker_style in zip(MARKER_STEPS, MARKER_STYLES):
            if len(val_steps) > 0:
                step_idx = np.argmin(np.abs(val_steps - step))
                if step_idx < len(perp_mean):
                    ax_right.scatter(perp_mean[step_idx], recon_mean[step_idx], 
                                   color=cfg["color"], marker=marker_style, 
                                   s=80, zorder=5, edgecolors='black', linewidths=0.5)
    
    ax_right.set_xlabel("Perplexity", fontsize=13)
    ax_right.set_ylabel("Reconstruction Error (MSE)", fontsize=13)
    ax_right.set_yscale('log')
    ax_right.tick_params(axis='both', which='major', labelsize=11)
    ax_right.grid(True, linestyle=':', alpha=0.6)
    
    # === Create marker legend entries ===
    marker_handles = []
    for step, label, marker_style in zip(MARKER_STEPS, MARKER_LABELS, MARKER_STYLES):
        marker_handle = plt.Line2D([0], [0], color='gray', marker=marker_style, 
                                    linestyle='None', markersize=10, label=f'{label} steps',
                                    markeredgecolor='black', markeredgewidth=0.5)
        marker_handles.append(marker_handle)
    
    # === SINGLE SHARED LEGEND (two rows below both plots) ===
    # Row 1: 4 experiment configurations (centered)
    # Row 2: 3 checkpoint markers (centered)
    
    # Reorder legend handles: Gradient (Baseline), EMA, Gradient + Restart, EMA + Restart
    if len(legend_handles) == 4:
        legend_handles = [legend_handles[0], legend_handles[2], legend_handles[1], legend_handles[3]]
    
    fig.legend(handles=legend_handles, 
               loc='upper center', 
               bbox_to_anchor=(0.5, 0.08),
               ncol=4,
               fontsize=14,
               frameon=True,
               fancybox=True)
    
    fig.legend(handles=marker_handles, 
               loc='upper center', 
               bbox_to_anchor=(0.5, -0.02),
               ncol=3,
               fontsize=14,
               frameon=True,
               fancybox=True)
    
    # Adjust layout with more horizontal space between plots
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22, wspace=0.3)
    
    # Save the plot
    plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_dual_validation_panel.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_cross_dataset_usage(data, exp_keys):
    """
    Cross-dataset comparison: Codebook utilization over training
    Left: mnist, Right: fashion_mnist
    Shared legend, NO markers on lines.
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    legend_handles = []
    datasets_to_plot = [("mnist", ax_left, "MNIST"), ("fashion_mnist", ax_right, "FashionMNIST")]
    
    for dataset, ax, title in datasets_to_plot:
        if dataset not in data:
            continue
        experiments = data[dataset]
        
        for exp in exp_keys:
            if exp not in experiments:
                continue
            usage_data = experiments[exp]["val"]["usage"]
            val_steps = experiments[exp]["val_steps"]
            
            if usage_data.size == 0:
                continue
            
            usage_mean = np.mean(usage_data, axis=0)
            usage_std = np.std(usage_data, axis=0)
            cfg = EXP_CONFIG[exp]
            
            ax.plot(val_steps, usage_mean, 
                    color=cfg["color"], linestyle=cfg["style"], 
                    linewidth=2.0, alpha=0.8)
            ax.fill_between(val_steps, usage_mean - usage_std, usage_mean + usage_std, 
                            color=cfg["color"], alpha=0.1)
        
        ax.set_xlabel("Steps", fontsize=13)
        ax.set_ylabel("Codebook Usage (%)", fontsize=13)
        ax.set_ylim(-5, 105)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=11)
        ax.grid(True, linestyle=':', alpha=0.6)
    
    # Create legend handles (once)
    for exp in exp_keys:
        cfg = EXP_CONFIG[exp]
        handle = plt.Line2D([0], [0], color=cfg["color"], linestyle=cfg["style"], 
                            linewidth=2.0, label=cfg["label"])
        legend_handles.append(handle)
    
    # Reorder: Gradient (Baseline), EMA, Gradient + Restart, EMA + Restart
    if len(legend_handles) == 4:
        legend_handles = [legend_handles[0], legend_handles[2], legend_handles[1], legend_handles[3]]
    
    fig.legend(handles=legend_handles, 
               loc='upper center', 
               bbox_to_anchor=(0.5, 0.02),
               ncol=4,
               fontsize=14,
               frameon=True,
               fancybox=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18, wspace=0.3)
    
    plt.savefig(os.path.join(EXPORT_DIR, "cross_dataset_usage_comparison.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_cross_dataset_mse(data, exp_keys):
    """
    Cross-dataset comparison: Validation MSE over training
    Left: mnist, Right: fashion_mnist
    Shared legend, NO markers on lines.
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    legend_handles = []
    datasets_to_plot = [("mnist", ax_left, "MNIST"), ("fashion_mnist", ax_right, "FashionMNIST")]
    
    for dataset, ax, title in datasets_to_plot:
        if dataset not in data:
            continue
        experiments = data[dataset]
        
        for exp in exp_keys:
            if exp not in experiments:
                continue
            recon_data = experiments[exp]["val"]["recon"]
            val_steps = experiments[exp]["val_steps"]
            
            if recon_data.size == 0:
                continue
            
            recon_mean = np.mean(recon_data, axis=0)
            recon_std = np.std(recon_data, axis=0)
            cfg = EXP_CONFIG[exp]
            
            ax.plot(val_steps, recon_mean, 
                    color=cfg["color"], linestyle=cfg["style"], 
                    linewidth=2.0, alpha=0.8)
            ax.fill_between(val_steps, recon_mean - recon_std, recon_mean + recon_std, 
                            color=cfg["color"], alpha=0.1)
        
        ax.set_xlabel("Steps", fontsize=13)
        ax.set_ylabel("Reconstruction Error (MSE)", fontsize=13)
        ax.set_yscale('log')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=11)
        ax.grid(True, linestyle=':', alpha=0.6)
    
    # Create legend handles (once)
    for exp in exp_keys:
        cfg = EXP_CONFIG[exp]
        handle = plt.Line2D([0], [0], color=cfg["color"], linestyle=cfg["style"], 
                            linewidth=2.0, label=cfg["label"])
        legend_handles.append(handle)
    
    # Reorder: Gradient (Baseline), EMA, Gradient + Restart, EMA + Restart
    if len(legend_handles) == 4:
        legend_handles = [legend_handles[0], legend_handles[2], legend_handles[1], legend_handles[3]]
    
    fig.legend(handles=legend_handles, 
               loc='upper center', 
               bbox_to_anchor=(0.5, 0.02),
               ncol=4,
               fontsize=14,
               frameon=True,
               fancybox=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18, wspace=0.3)
    
    plt.savefig(os.path.join(EXPORT_DIR, "cross_dataset_mse_comparison.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_cross_dataset_perplexity(data, exp_keys):
    """
    Cross-dataset comparison: Perplexity over training
    Left: mnist, Right: fashion_mnist
    Shared legend, NO markers on lines.
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    legend_handles = []
    datasets_to_plot = [("mnist", ax_left, "MNIST"), ("fashion_mnist", ax_right, "FashionMNIST")]
    
    for dataset, ax, title in datasets_to_plot:
        if dataset not in data:
            continue
        experiments = data[dataset]
        
        for exp in exp_keys:
            if exp not in experiments:
                continue
            perp_data = experiments[exp]["val"]["perplexity"]
            val_steps = experiments[exp]["val_steps"]
            
            if perp_data.size == 0:
                continue
            
            perp_mean = np.mean(perp_data, axis=0)
            perp_std = np.std(perp_data, axis=0)
            cfg = EXP_CONFIG[exp]
            
            ax.plot(val_steps, perp_mean, 
                    color=cfg["color"], linestyle=cfg["style"], 
                    linewidth=2.0, alpha=0.8)
            ax.fill_between(val_steps, perp_mean - perp_std, perp_mean + perp_std, 
                            color=cfg["color"], alpha=0.1)
        
        ax.set_xlabel("Steps", fontsize=13)
        ax.set_ylabel("Perplexity", fontsize=13)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=11)
        ax.grid(True, linestyle=':', alpha=0.6)
    
    # Create legend handles (once)
    for exp in exp_keys:
        cfg = EXP_CONFIG[exp]
        handle = plt.Line2D([0], [0], color=cfg["color"], linestyle=cfg["style"], 
                            linewidth=2.0, label=cfg["label"])
        legend_handles.append(handle)
    
    # Reorder: Gradient (Baseline), EMA, Gradient + Restart, EMA + Restart
    if len(legend_handles) == 4:
        legend_handles = [legend_handles[0], legend_handles[2], legend_handles[1], legend_handles[3]]
    
    fig.legend(handles=legend_handles, 
               loc='upper center', 
               bbox_to_anchor=(0.5, 0.02),
               ncol=4,
               fontsize=14,
               frameon=True,
               fancybox=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18, wspace=0.3)
    
    plt.savefig(os.path.join(EXPORT_DIR, "cross_dataset_perplexity_comparison.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_cross_dataset_trajectory(data, exp_keys):
    """
    Cross-dataset comparison: MSE vs Perplexity trajectory
    Left: mnist, Right: fashion_mnist
    Shared legend, WITH markers at 2k, 5k, 20k steps.
    """
    MARKER_STEPS = [2000, 5000, 20000]
    MARKER_LABELS = ['2k', '5k', '20k']
    MARKER_STYLES = ['o', 's', 'D']
    
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    legend_handles = []
    datasets_to_plot = [("mnist", ax_left, "MNIST"), ("fashion_mnist", ax_right, "FashionMNIST")]
    
    for dataset, ax, title in datasets_to_plot:
        if dataset not in data:
            continue
        experiments = data[dataset]
        
        for exp in exp_keys:
            if exp not in experiments:
                continue
            perp_data = experiments[exp]["val"]["perplexity"]
            recon_data = experiments[exp]["val"]["recon"]
            val_steps = experiments[exp]["val_steps"]
            
            if perp_data.size == 0 or recon_data.size == 0:
                continue
            
            perp_mean = np.mean(perp_data, axis=0)
            recon_mean = np.mean(recon_data, axis=0)
            cfg = EXP_CONFIG[exp]
            
            ax.plot(perp_mean, recon_mean, 
                    color=cfg["color"], linestyle=cfg["style"], 
                    linewidth=2.0, alpha=0.8)
            
            # Add markers at specific steps
            for step, marker_style in zip(MARKER_STEPS, MARKER_STYLES):
                if len(val_steps) > 0:
                    step_idx = np.argmin(np.abs(val_steps - step))
                    if step_idx < len(perp_mean):
                        ax.scatter(perp_mean[step_idx], recon_mean[step_idx], 
                                   color=cfg["color"], marker=marker_style, 
                                   s=80, zorder=5, edgecolors='black', linewidths=0.5)
        
        ax.set_xlabel("Perplexity", fontsize=13)
        ax.set_ylabel("Reconstruction Error (MSE)", fontsize=13)
        ax.set_yscale('log')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=11)
        ax.grid(True, linestyle=':', alpha=0.6)
    
    # Create experiment legend handles (once)
    for exp in exp_keys:
        cfg = EXP_CONFIG[exp]
        handle = plt.Line2D([0], [0], color=cfg["color"], linestyle=cfg["style"], 
                            linewidth=2.0, label=cfg["label"])
        legend_handles.append(handle)
    
    # Reorder: Gradient (Baseline), EMA, Gradient + Restart, EMA + Restart
    if len(legend_handles) == 4:
        legend_handles = [legend_handles[0], legend_handles[2], legend_handles[1], legend_handles[3]]
    
    # Create marker legend entries
    marker_handles = []
    for step, label, marker_style in zip(MARKER_STEPS, MARKER_LABELS, MARKER_STYLES):
        marker_handle = plt.Line2D([0], [0], color='gray', marker=marker_style, 
                                    linestyle='None', markersize=10, label=f'{label} steps',
                                    markeredgecolor='black', markeredgewidth=0.5)
        marker_handles.append(marker_handle)
    
    # Two-row legend
    fig.legend(handles=legend_handles, 
               loc='upper center', 
               bbox_to_anchor=(0.5, 0.08),
               ncol=4,
               fontsize=14,
               frameon=True,
               fancybox=True)
    
    fig.legend(handles=marker_handles, 
               loc='upper center', 
               bbox_to_anchor=(0.5, -0.02),
               ncol=3,
               fontsize=14,
               frameon=True,
               fancybox=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22, wspace=0.3)
    
    plt.savefig(os.path.join(EXPORT_DIR, "cross_dataset_trajectory_comparison.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()


def generate_plots(data):
    os.makedirs(EXPORT_DIR, exist_ok=True)
    
    plt.rcParams.update({'font.size': 12})
    
    # --- LEGEND SETTINGS ---
    LEGEND_KWARGS = {
        'loc': 'upper center', 
        'bbox_to_anchor': (0.5, -0.12), 
        'ncol': 2, 
        'fontsize': 15,  
        'frameon': True,
        'fancybox': True
    }

    for dataset, experiments in data.items():
        print(f"Processing Plots for {dataset}...")
        
        # Get available experiments
        exp_keys = [k for k in PLOT_ORDER if k in experiments]

        # Helper for formatting
        def format_ax(ax, xlabel="Steps", ylabel="", yscale="linear", ylim=None, active_keys=None, reserve_legend=False):
            ax.set_xlabel(xlabel, fontsize=14)
            ax.set_ylabel(ylabel, fontsize=14)
            ax.tick_params(axis='both', which='major', labelsize=12)
            if yscale == "log": ax.set_yscale('log')
            if ylim: ax.set_ylim(ylim)
            ax.grid(True, linestyle=':', alpha=0.6)
            
            if active_keys is None:
                active_keys = PLOT_ORDER

            # CRITICAL: LAYOUT ORDER FOR LEGEND (Row-Major fill)
            # Row 1: Gradient (L) | EMA (R)
            # Row 2: Grad+Rest(L) | EMA+Rest(R)
            legend_grid_order = [
                "Exp1_Gradient_Baseline", # Row 1 Left
                "Exp3_EMA_Baseline",      # Row 1 Right
                "Exp2_Gradient_Restart",  # Row 2 Left
                "Exp4_EMA_Restart"        # Row 2 Right
            ]

            dummy_lines = []
            for name in legend_grid_order:
                if name in active_keys:
                    # Visible Handle
                    cfg = EXP_CONFIG[name]
                    line = plt.Line2D([0], [0], color=cfg["color"], linestyle=cfg["style"], lw=2, label=cfg["label"])
                    dummy_lines.append(line)
                elif reserve_legend:
                    # Invisible "Ghost" Handle to hold the grid cell open
                    # label=" " creates a blank entry. 
                    # color="none" makes the line invisible.
                    line = plt.Line2D([0], [0], color="none", linestyle="none", label=" ")
                    dummy_lines.append(line)
            
            if dummy_lines:
                ax.legend(handles=dummy_lines, **LEGEND_KWARGS)

        # Pre-calc Global Scaling
        all_perp = []
        all_recon = []
        for exp in exp_keys:
            p_data = experiments[exp]["train"]["perplexity"]
            r_data = experiments[exp]["train"]["recon"]
            if p_data.size > 0: all_perp.append(p_data)
            if r_data.size > 0: all_recon.append(r_data)
        
        perp_lims = (None, None)
        recon_lims = (None, None)
        if all_perp and all_recon:
            flat_perp = np.concatenate([p.flatten() for p in all_perp])
            flat_recon = np.concatenate([r.flatten() for r in all_recon])
            p_min, p_max = flat_perp.min(), flat_perp.max()
            p_pad = (p_max - p_min) * 0.05
            perp_lims = (p_min - p_pad, p_max + p_pad)
            r_min, r_max = flat_recon.min(), flat_recon.max()
            recon_lims = (r_min * 0.9, r_max * 1.1)

        # ==========================================
        # 1. NARRATIVE PHASE PLOTS
        # ==========================================

        # PHASE 1: Gradient Only
        fig, ax = plt.subplots(figsize=(8, 6.5)) 
        phase1_keys = ["Exp1_Gradient_Baseline"]
        for exp in phase1_keys:
            if exp in experiments and experiments[exp]["train"]["usage"].size > 0:
                plot_single_curve(ax, exp, experiments[exp]["train"]["usage"], smooth=True)
        # reserve_legend=True adds empty slots for the missing 3 lines
        format_ax(ax, ylabel="Codebook Usage Percentage", ylim=(-5, 105), active_keys=phase1_keys, reserve_legend=True)
        plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_phase1_collapse.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # PHASE 2: Gradient vs EMA
        fig, ax = plt.subplots(figsize=(8, 6.5))
        phase2_keys = ["Exp1_Gradient_Baseline", "Exp3_EMA_Baseline"]
        for exp in phase2_keys:
            if exp in experiments and experiments[exp]["train"]["usage"].size > 0:
                plot_single_curve(ax, exp, experiments[exp]["train"]["usage"], smooth=True)
        # reserve_legend=True adds empty slots for the missing restart lines
        format_ax(ax, ylabel="Codebook Usage Percentage", ylim=(-5, 105), active_keys=phase2_keys, reserve_legend=True)
        plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_phase2_grad_vs_ema.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # PHASE 3: Full Comparison
        fig, ax = plt.subplots(figsize=(8, 6.5))
        for exp_name in exp_keys:
            if experiments[exp_name]["train"]["usage"].size > 0:
                plot_single_curve(ax, exp_name, experiments[exp_name]["train"]["usage"], smooth=True)
        format_ax(ax, ylabel="Codebook Usage Percentage", ylim=(-5, 105), active_keys=exp_keys, reserve_legend=True)
        plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_phase3_full_usage.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # ==========================================
        # 2. STANDARD METRIC PLOTS
        # ==========================================
        def make_time_plot(metric, mode, filename, smooth=False, ylog=False):
            fig, ax = plt.subplots(figsize=(10, 7.5)) # Taller for full legend
            for exp in exp_keys:
                runs = experiments[exp][mode][metric]
                xaxis = experiments[exp]["val_steps"] if mode == "val" else None
                if runs.size > 0:
                    plot_single_curve(ax, exp, runs, x_axis=xaxis, smooth=smooth)
            format_ax(ax, ylabel=METRICS[metric]["ylabel"], yscale="log" if ylog else "linear", active_keys=exp_keys)
            plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_{filename}.png"), dpi=300, bbox_inches='tight')
            plt.close()

        make_time_plot("usage", "train", "train_usage", smooth=True)
        make_time_plot("recon", "train", "train_recon", smooth=True, ylog=True)
        make_time_plot("perplexity", "train", "train_perplexity", smooth=True)
        make_time_plot("usage", "val", "val_usage")
        make_time_plot("recon", "val", "val_recon", ylog=True)
        make_time_plot("perplexity", "val", "val_perplexity")

        # ==========================================
        # 3. ADVANCED ANALYSIS & TRAJECTORIES
        # ==========================================
        
        # Pure Val MSE
        fig, ax = plt.subplots(figsize=(10, 7.5))
        for exp in exp_keys:
            runs = experiments[exp]["val"]["recon"]
            steps = experiments[exp]["val_steps"]
            if runs.size > 0:
                plot_single_curve(ax, exp, runs, x_axis=steps, smooth=False)
        format_ax(ax, ylabel="MSE", yscale="log", active_keys=exp_keys)
        plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_comparison_pure_val_mse.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # Trajectories
        traj_configs = [
            ("perplexity", "recon", 1000, 20, "1k"),
            ("perplexity", "recon", 2000, 20, "2k"),
            ("perplexity", "recon", None, 100, "full"),
            ("usage",      "recon", 1000, 20, "1k"),
            ("usage",      "recon", 2000, 20, "2k"),
            ("usage",      "recon", None, 100, "full"),
        ]

        modes = ["train", "val"]
        for mode in modes:
            for x_metric, y_metric, limit_steps, win, fname_suf in traj_configs:
                
                plot_phases = (x_metric == "perplexity" and fname_suf == "1k")
                if plot_phases:
                    phases = [("phase1", ["Exp1_Gradient_Baseline"]),
                              ("phase2", ["Exp1_Gradient_Baseline", "Exp3_EMA_Baseline"]),
                              ("phase3", exp_keys)]
                else:
                    phases = [("standard", exp_keys)]

                for phase_name, current_exp_keys in phases:
                    fig, ax = plt.subplots(figsize=(8, 6.5))
                    has_data = False
                    for exp in current_exp_keys:
                        if exp not in experiments: continue
                        x_data = experiments[exp][mode][x_metric]
                        y_data = experiments[exp][mode][y_metric]
                        if x_data.size == 0 or y_data.size == 0: continue
                        has_data = True

                        if limit_steps:
                            if mode == "train": limit_idx = min(limit_steps, x_data.shape[1])
                            else: limit_idx = min(np.searchsorted(experiments[exp]["val_steps"], limit_steps), x_data.shape[1])
                        else: limit_idx = x_data.shape[1]

                        x_runs = x_data[:, :limit_idx]
                        y_runs = y_data[:, :limit_idx]
                        
                        if mode == "train" and x_runs.shape[1] > win:
                            x_smooth = np.array([smooth_curve(r, win) for r in x_runs])
                            y_smooth = np.array([smooth_curve(r, win) for r in y_runs])
                        else:
                            x_smooth, y_smooth = x_runs, y_runs

                        marker = 'o' if mode == 'val' else None 
                        plot_trajectory(ax, exp, x_smooth, y_smooth, marker_style=marker)

                    if has_data:
                        # For trajectory phases, use consistent legend if phases are used
                        reserve = True if plot_phases else False
                        format_ax(ax, xlabel=METRICS[x_metric]["ylabel"], ylabel=METRICS[y_metric]["ylabel"], yscale="log", active_keys=current_exp_keys, reserve_legend=reserve)
                        
                        if mode == "train" and x_metric == "perplexity" and y_metric == "recon":
                            if perp_lims[0]: ax.set_xlim(perp_lims)
                            if recon_lims[0]: ax.set_ylim(recon_lims)

                        out_name = f"{dataset}_{mode}_mse_vs_{x_metric}_{fname_suf}_{phase_name}.png" if plot_phases else f"{dataset}_{mode}_mse_vs_{x_metric}_{fname_suf}.png"
                        plt.savefig(os.path.join(EXPORT_DIR, out_name), dpi=300, bbox_inches='tight')
                    plt.close()

        # Zoomed Usage
        fig, ax = plt.subplots(figsize=(10, 7.5))
        for exp in exp_keys:
            runs = experiments[exp]["train"]["usage"]
            if runs.size > 0:
                short_runs = runs[:, :2000] if runs.shape[1] > 2000 else runs
                plot_single_curve(ax, exp, short_runs, smooth=False) 
        format_ax(ax, ylabel="Codebook Usage Percentage", ylim=(-5, 105), active_keys=exp_keys)
        plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_zoom_early_usage.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # Zoomed MSE
        fig, ax = plt.subplots(figsize=(10, 7.5))
        for exp in exp_keys:
            runs = experiments[exp]["train"]["recon"]
            if runs.size > 0:
                short_runs = runs[:, :2000] if runs.shape[1] > 2000 else runs
                plot_single_curve(ax, exp, short_runs, smooth=True, window=20)
        format_ax(ax, ylabel="Reconstruction Error (MSE)", yscale="log", active_keys=exp_keys)
        plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_zoom_early_mse.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # ==========================================
        # 4. DUAL VALIDATION PANEL (Usage + MSE vs Perplexity)
        # ==========================================
        plot_dual_validation_panel(data, dataset, experiments, exp_keys)

def plot_final_bars(data):
    for metric in METRICS:
        for dataset, experiments in data.items():
            exp_names = [k for k in PLOT_ORDER if k in experiments]
            means, stds, labels, colors, hatches = [], [], [], [], []
            for exp in exp_names:
                runs = experiments[exp]["val"][metric]
                if runs.size == 0: continue
                final_vals = np.mean(runs[:, -5:], axis=1)
                means.append(np.mean(final_vals))
                stds.append(np.std(final_vals))
                labels.append(EXP_CONFIG[exp]["label"])
                colors.append(EXP_CONFIG[exp]["color"])
                hatches.append(EXP_CONFIG[exp]["hatch"])
            if not means: continue
            
            plt.figure(figsize=(8, 7.5))
            bars = plt.bar(np.arange(len(means)), means, yerr=stds, color=colors, capsize=5, alpha=0.8, edgecolor='black')
            for bar, hatch in zip(bars, hatches): bar.set_hatch(hatch)
            
            plt.xticks(np.arange(len(means)), labels, rotation=20, ha="right", fontsize=12)
            plt.ylabel(METRICS[metric]["ylabel"], fontsize=14)
            plt.tick_params(axis='y', labelsize=12)
            plt.grid(axis='y', linestyle=':', alpha=0.6)
            if metric == "recon": plt.yscale('log')
            plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_bar_final_{metric}.png"), dpi=300, bbox_inches='tight')
            plt.close()

def generate_tables(data):
    os.makedirs(EXPORT_DIR, exist_ok=True)
    for dataset, experiments in data.items():
        table_rows = []
        for exp_name in [k for k in PLOT_ORDER if k in experiments]:
            row = {"Method": EXP_CONFIG[exp_name]["label"]}
            
            # Usage with std
            runs = experiments[exp_name]["val"]["usage"]
            if runs.size > 0:
                final_vals = np.mean(runs[:, -5:], axis=1)  # Mean of last 5 steps per seed
                mean_val = np.mean(final_vals)
                std_val = np.std(final_vals)
                row["Usage (\\%)"] = f"${mean_val:.1f} \\pm {std_val:.1f}$"
            else:
                row["Usage (\\%)"] = "N/A"
            
            # Recon MSE with std
            runs = experiments[exp_name]["val"]["recon"]
            if runs.size > 0:
                final_vals = np.mean(runs[:, -5:], axis=1)
                mean_val = np.mean(final_vals)
                std_val = np.std(final_vals)
                row["Recon MSE"] = f"${mean_val:.4f} \\pm {std_val:.4f}$"
            else:
                row["Recon MSE"] = "N/A"
            
            # Perplexity with std
            runs = experiments[exp_name]["val"]["perplexity"]
            if runs.size > 0:
                final_vals = np.mean(runs[:, -5:], axis=1)
                mean_val = np.mean(final_vals)
                std_val = np.std(final_vals)
                row["Perplexity"] = f"${mean_val:.1f} \\pm {std_val:.1f}$"
            else:
                row["Perplexity"] = "N/A"
            
            table_rows.append(row)
        df = pd.DataFrame(table_rows)
        latex_code = df.to_latex(index=False, escape=False, column_format="lccc", caption=f"Final Validation Metrics ({dataset})")
        with open(os.path.join(EXPORT_DIR, f"{dataset}_table_leaderboard.tex"), "w") as f:
            f.write(latex_code)


def plot_usage_boxplots(data):
    """
    Create boxplots for final codebook usage on validation set for each dataset.
    Shows the distribution across seeds for the 4 experiment configurations.
    """
    for dataset, experiments in data.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        
        box_data = []
        labels = []
        colors = []
        
        # Reorder experiments for consistent display
        ordered_exps = [
            "Exp1_Gradient_Baseline",
            "Exp3_EMA_Baseline", 
            "Exp2_Gradient_Restart",
            "Exp4_EMA_Restart"
        ]
        
        for exp in ordered_exps:
            if exp not in experiments:
                continue
            runs = experiments[exp]["val"]["usage"]
            if runs.size == 0:
                continue
            
            # Get final usage values (mean of last 5 validation points per seed)
            final_vals = np.mean(runs[:, -5:], axis=1)
            box_data.append(final_vals)
            labels.append(EXP_CONFIG[exp]["label"])
            colors.append(EXP_CONFIG[exp]["color"])
        
        if not box_data:
            continue
        
        # Create boxplot
        bp = ax.boxplot(box_data, patch_artist=True, labels=labels)
        
        # Color the boxes
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Style the plot
        ax.set_ylabel("Final Codebook Usage (%)", fontsize=14)
        ax.set_ylim(-5, 105)
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.grid(axis='y', linestyle=':', alpha=0.6)
        
        # Rotate x labels for readability
        plt.xticks(rotation=15, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(EXPORT_DIR, f"{dataset}_boxplot_final_usage.png"), 
                    dpi=300, bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    print("Loading Data...")
    raw_data = load_data()
    if not raw_data:
        print("No data found!")
    else:
        generate_plots(raw_data)
        plot_final_bars(raw_data)
        plot_usage_boxplots(raw_data)
        generate_tables(raw_data)
        
        # Cross-dataset comparison plots
        exp_keys = list(PLOT_ORDER)
        print("Generating cross-dataset comparison plots...")
        plot_cross_dataset_usage(raw_data, exp_keys)
        plot_cross_dataset_mse(raw_data, exp_keys)
        plot_cross_dataset_perplexity(raw_data, exp_keys)
        plot_cross_dataset_trajectory(raw_data, exp_keys)
        
        print(f"\nAll assets saved to '{EXPORT_DIR}'")