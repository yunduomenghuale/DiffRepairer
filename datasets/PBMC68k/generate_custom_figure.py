#!/usr/bin/env python3
"""
Custom comprehensive chart generation script - PBMC3k dataset
Layout:
  A. Top left: Point-line chart - Three biological indicators: Cell Sep, DEG Pres, Marker
  B. Top right: Bar chart - MSE
  C. Bottom left: Grouped boxplot - MSE, Pearson, PR-AUC
  D. Bottom right: Heatmap - Comprehensive performance matrix
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import sys

# Add project path
sys.path.append(str(Path(__file__).parent.parent.parent))
from common.data import ExpressionPairWithCellTypeDataset

# Configuration
DATASET_DIR = Path(__file__).parent
REPORTS_DIR = DATASET_DIR / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'
PROCESSED_DIR = DATASET_DIR / 'processed'

# Model color and order
MODEL_ORDER = ['CQN', 'MAGIC', 'VAE', 'DAE', 'Diffusion']
COLORS = {
    'CQN': '#7f7f7f',
    'MAGIC': '#8c564b',
    'VAE': '#17becf',
    'DAE': '#2ca02c',
    'Diffusion': '#d62728'
}

# Set global font
plt.rcParams['font.size'] = 11
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'


def load_data():
    """Load all evaluation data"""
    # Load biological evaluation data
    bio_eval_file = REPORTS_DIR / 'biological_evaluation.json'
    if bio_eval_file.exists():
        with open(bio_eval_file, 'r') as f:
            bio_data = json.load(f)
    else:
        bio_data = {}
    
    # Load comprehensive comparison data
    comp_file = REPORTS_DIR / 'comprehensive_baseline_comparison.json'
    if comp_file.exists():
        with open(comp_file, 'r') as f:
            comp_data = json.load(f)
    else:
        comp_data = {}
    
    return bio_data, comp_data


def plot_biological_line_chart(ax, bio_data):
    """
    Subgraph A: Lollipop chart - Three biological indicators: Cell Sep, DEG Pres, Marker
    """
    if not bio_data:
        ax.text(0.5, 0.5, 'No biological evaluation data', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        return
    
    models = []
    cell_sep_scores = []
    deg_pres_scores = []
    marker_scores = []
    
    for model in MODEL_ORDER:
        model_key = model.lower()
        if model_key in bio_data and 'biological_score' in bio_data[model_key]:
            models.append(model)
            
            bio_score = bio_data[model_key]['biological_score']
            
            # Cell Separation Score (normalized to 0-1)
            cell_sep = bio_score.get('cell_separation', 0) / 100.0
            cell_sep_scores.append(cell_sep)
            
            # DEG Preservation Score (normalized to 0-1)
            deg_pres = bio_score.get('deg_preservation', 0) / 100.0
            deg_pres_scores.append(deg_pres)
            
            # Marker Recovery Score (normalized to 0-1)
            marker = bio_score.get('marker_recovery', 0) / 100.0
            marker_scores.append(marker)
    
    if not models:
        ax.text(0.5, 0.5, 'No data available', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        return
    
    # Reverse y-axis order (bottom to top)
    y_positions = np.arange(len(models))
    
    # Vertical offset to avoid overlap
    offset = 0.2
    
    # Draw lollipops for the three indicators for each model
    for i, model in enumerate(models):
        y_base = i
        
        # Cell Separation - circle, solid line (top, +offset)
        y_cell = y_base + offset
        ax.hlines(y_cell, 0, cell_sep_scores[i], colors='#1f77b4', 
                 linewidth=3, linestyle='-', alpha=0.8)
        ax.plot(cell_sep_scores[i], y_cell, 'o', color='#1f77b4', 
               markersize=12, markeredgewidth=2, markeredgecolor='black', alpha=0.9)
        
        # DEG Preservation - square, dashed line (middle, y_base)
        ax.hlines(y_base, 0, deg_pres_scores[i], colors='#ff7f0e', 
                 linewidth=3, linestyle='--', alpha=0.6)
        ax.plot(deg_pres_scores[i], y_base, 's', color='#ff7f0e', 
               markersize=10, markeredgewidth=2, markeredgecolor='black', alpha=0.9)
        
        # Marker Recovery - triangle, dash-dot line (bottom, -offset)
        y_marker = y_base - offset
        ax.hlines(y_marker, 0, marker_scores[i], colors='#2ca02c', 
                 linewidth=3, linestyle='-.', alpha=0.6)
        ax.plot(marker_scores[i], y_marker, '^', color='#2ca02c', 
               markersize=10, markeredgewidth=2, markeredgecolor='black', alpha=0.9)
    
    # Set axes
    ax.set_yticks(y_positions)
    ax.set_yticklabels(models, fontsize=12, fontweight='bold')
    ax.set_xlabel('Score ↑', fontsize=13, fontweight='bold')
    ax.set_title('A. Biological Metrics', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, 1.0)
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=1)
    
    # Add legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='#1f77b4', linestyle='-',
               markersize=10, linewidth=3, markeredgecolor='black', markeredgewidth=1.5,
               label='Cell Sep', alpha=0.9),
        Line2D([0], [0], marker='s', color='#ff7f0e', linestyle='--',
               markersize=9, linewidth=3, markeredgecolor='black', markeredgewidth=1.5,
               label='DEG Pres', alpha=0.9),
        Line2D([0], [0], marker='^', color='#2ca02c', linestyle='-.',
               markersize=9, linewidth=3, markeredgecolor='black', markeredgewidth=1.5,
               label='Marker', alpha=0.9)
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10, 
             framealpha=0.95, edgecolor='black', fancybox=False)
    
    # Beautify borders
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('black')


def plot_mse_bar_chart(ax, comp_data):
    """
    Subgraph B: Bar chart - MSE
    """
    if not comp_data:
        ax.text(0.5, 0.5, 'No comparison data', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        return
    
    models = []
    mse_values = []
    
    for model in MODEL_ORDER:
        model_key = model.lower()
        if model_key in comp_data:
            models.append(model)
            mse = comp_data[model_key].get('mse', 0)
            mse_values.append(mse)
    
    if not models:
        ax.text(0.5, 0.5, 'No data available', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        return
    
    x_pos = np.arange(len(models))
    # Uniform color to medium blue (#A0C8D8)
    bars = ax.bar(x_pos, mse_values, color='#A0C8D8', 
                  alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add numerical labels
    for bar, val in zip(bars, mse_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, fontsize=12, fontweight='bold')
    ax.set_ylabel('MSE (TPM Space) ↓', fontsize=13, fontweight='bold')
    ax.set_title('B. Mean Squared Error', fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    
    # Beautify borders
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('black')


def plot_grouped_boxplot(ax, comp_data):
    """
    Subgraph C: Bar chart + error bars - Pearson, PR-AUC
    """
    # Load test data and predictions
    test_file = PROCESSED_DIR / 'test.npz'
    test_ct_file = PROCESSED_DIR / 'test_cell_type_ids.npy'
    
    if not test_file.exists():
        ax.text(0.5, 0.5, 'No test data available', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        return
    
    test_data = ExpressionPairWithCellTypeDataset(str(test_file), str(test_ct_file))
    stats = np.load(PROCESSED_DIR / 'stats.npz')
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    # Prepare data
    pearson_means = []
    pearson_stds = []
    prauc_means = []
    prauc_stds = []
    labels = []
    
    for model in MODEL_ORDER:
        # Load predictions
        pred_file = REPORTS_DIR / f'{model.lower()}_predictions.npy'
        if not pred_file.exists():
            continue
        
        preds_norm = np.load(pred_file)
        
        # Denormalize to calculate metrics
        y_true_denorm = test_data.y * gene_std + gene_mean
        y_pred_denorm = preds_norm * gene_std + gene_mean
        
        # Calculate Pearson correlation coefficient for each sample
        from scipy.stats import pearsonr
        per_sample_pearson = []
        for i in range(y_true_denorm.shape[0]):
            if y_true_denorm[i].std() > 1e-6 and y_pred_denorm[i].std() > 1e-6:
                pr, _ = pearsonr(y_true_denorm[i], y_pred_denorm[i])
                if not np.isnan(pr):
                    per_sample_pearson.append(pr)
        
        # Calculate PR-AUC for each sample
        from sklearn.metrics import precision_recall_curve, auc
        per_sample_prauc = []
        for i in range(y_true_denorm.shape[0]):
            y_true_binary = (y_true_denorm[i] > 1.0).astype(int)
            if len(np.unique(y_true_binary)) > 1:  # Need at least two classes
                precision, recall, _ = precision_recall_curve(y_true_binary, y_pred_denorm[i])
                pr_auc = auc(recall, precision)
                if not np.isnan(pr_auc):
                    per_sample_prauc.append(pr_auc)
        
        # Calculate mean and standard deviation
        pearson_means.append(np.mean(per_sample_pearson) if per_sample_pearson else 0)
        pearson_stds.append(np.std(per_sample_pearson) if per_sample_pearson else 0)
        prauc_means.append(np.mean(per_sample_prauc) if per_sample_prauc else 0)
        prauc_stds.append(np.std(per_sample_prauc) if per_sample_prauc else 0)
        labels.append(model)
    
    if not labels:
        ax.text(0.5, 0.5, 'No prediction data available', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        return
    
    # Prepare for plotting
    x = np.arange(len(labels))
    width = 0.35  # Bar width
    
    # Draw bar chart (Pearson: light purple #C1CFE5, PR-AUC: dark purple #7262AC)
    bars1 = ax.bar(x - width/2, pearson_means, width, yerr=pearson_stds,
                   label='Pearson', color='#C1CFE5', alpha=0.8, 
                   edgecolor='black', linewidth=1.5,
                   error_kw={'linewidth': 1.5, 'ecolor': 'black', 'capsize': 3, 'capthick': 1.5})
    
    bars2 = ax.bar(x + width/2, prauc_means, width, yerr=prauc_stds,
                   label='PR-AUC', color='#7262AC', alpha=0.8,
                   edgecolor='black', linewidth=1.5,
                   error_kw={'linewidth': 1.5, 'ecolor': 'black', 'capsize': 3, 'capthick': 1.5})
    
    # Add numerical labels (3 decimal places) - close to the error bar cap, leaving a small gap to avoid overlap
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        # Use a small offset of 0.02 to make the label close to the error bar cap
        ax.text(bar1.get_x() + bar1.get_width()/2., height1 + pearson_stds[i] + 0.02,
               f'{pearson_means[i]:.3f}', ha='center', va='bottom', 
               fontsize=7, fontweight='bold')
        ax.text(bar2.get_x() + bar2.get_width()/2., height2 + prauc_stds[i] + 0.02,
               f'{prauc_means[i]:.3f}', ha='center', va='bottom',
               fontsize=7, fontweight='bold')
    
    # Set axes
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight='bold')
    ax.set_ylabel('Score ↑', fontsize=13, fontweight='bold')
    ax.set_title('C. Reconstruction Metrics (Mean ± SD)', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(0, 1.15)  # Increase the upper limit to 1.15 to leave enough space for labels
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9, edgecolor='black', fancybox=False)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    
    # Beautify borders
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('black')


def plot_heatmap_comprehensive(ax, bio_data, comp_data):
    """
    Subgraph D: Heatmap - Comprehensive performance matrix (removing Academic indicators)
    """
    models = []
    metrics = ['Pearson↑', 'PR-AUC↑', 'Cell Sep↑', 'DEG Pres↑', 'Marker↑']
    data_matrix = []
    
    for model in MODEL_ORDER:
        model_key = model.lower()
        
        # Check if data exists
        if model_key not in comp_data and model_key not in bio_data:
            continue
        
        models.append(model)
        row = []
        
        # Pearson (0-1 -> 0-100)
        pearson = comp_data.get(model_key, {}).get('pearson', 0) * 100
        row.append(pearson)
        
        # PR-AUC (0-1 -> 0-100) - corrected key name to pr_auc
        pr_auc = comp_data.get(model_key, {}).get('pr_auc', 0) * 100
        row.append(pr_auc)
        
        # Get biological_score
        bio_score = bio_data.get(model_key, {}).get('biological_score', {})
        
        # Cell Separation (0-100)
        cell_sep = bio_score.get('cell_separation', 0)
        row.append(cell_sep)
        
        # DEG Preservation (0-100)
        deg_pres = bio_score.get('deg_preservation', 0)
        row.append(deg_pres)
        
        # Marker Recovery (0-100)
        marker = bio_score.get('marker_recovery', 0)
        row.append(marker)
        
        data_matrix.append(row)
    
    if not models:
        ax.text(0.5, 0.5, 'No data available', 
               ha='center', va='center', transform=ax.transAxes, fontsize=12)
        return
    
    data_matrix = np.array(data_matrix)
    
    # Draw heatmap
    im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
    
    # Set ticks
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(metrics, fontsize=10, fontweight='bold', rotation=30, ha='right')
    ax.set_yticklabels(models, fontsize=11, fontweight='bold')
    
    # Add numerical labels (uniformly use black)
    for i in range(len(models)):
        for j in range(len(metrics)):
            ax.text(j, i, f'{data_matrix[i, j]:.1f}',
                   ha="center", va="center", color='black',
                   fontsize=9, fontweight='bold')
    
    ax.set_title('D. Comprehensive Performance Matrix', 
                fontsize=14, fontweight='bold', pad=15)
    
    # Add color bar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Score (0-100)', rotation=270, labelpad=20, 
                   fontsize=10, fontweight='bold')
    cbar.ax.tick_params(labelsize=9)
    
    # Border
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(2)


def create_custom_figure():
    """Create custom comprehensive chart"""
    print("\n" + "="*80)
    print("🎨 CREATING CUSTOM COMPREHENSIVE FIGURE - PBMC68k Dataset")
    print("="*80)
    
    print("\n[1/6] Loading data...")
    bio_data, comp_data = load_data()
    
    print("[2/6] Creating figure layout...")
    fig = plt.figure(figsize=(20, 16))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3,
                          left=0.07, right=0.97, top=0.95, bottom=0.06)
    
    # Subgraph A: Biological metrics point-line chart (top left)
    print("[3/6] Plotting biological metrics line chart...")
    ax1 = fig.add_subplot(gs[0, 0])
    plot_biological_line_chart(ax1, bio_data)
    
    # Subgraph B: MSE bar chart (top right)
    print("[4/6] Plotting MSE bar chart...")
    ax2 = fig.add_subplot(gs[0, 1])
    plot_mse_bar_chart(ax2, comp_data)
    
    # Subgraph C: Grouped boxplot (bottom left)
    print("[5/6] Plotting grouped boxplot...")
    ax3 = fig.add_subplot(gs[1, 0])
    plot_grouped_boxplot(ax3, comp_data)
    
    # Subgraph D: Comprehensive performance heatmap (bottom right)
    print("[6/6] Plotting comprehensive heatmap...")
    ax4 = fig.add_subplot(gs[1, 1])
    plot_heatmap_comprehensive(ax4, bio_data, comp_data)
    
    # Add main title (simplified)
    fig.suptitle('Performance Evaluation - PBMC68k Dataset', 
                fontsize=17, fontweight='bold', y=0.98)
    
    # Save
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_file = FIGURES_DIR / 'Figure_Custom_Comprehensive.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("\n" + "="*80)
    print("✅ CUSTOM COMPREHENSIVE FIGURE CREATED!")
    print("="*80)
    print(f"\n📁 Saved to: {output_file}")
    print(f"\n📊 Figure includes:")
    print(f"  A. Biological Metrics Line Chart (Cell Sep, DEG Pres, Marker)")
    print(f"  B. MSE Bar Chart")
    print(f"  C. Grouped Boxplot (MSE, Pearson, PR-AUC)")
    print(f"  D. Comprehensive Performance Heatmap")
    print(f"\n🎯 Ready for publication!")


if __name__ == '__main__':
    create_custom_figure()

