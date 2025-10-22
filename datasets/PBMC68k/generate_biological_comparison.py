#!/usr/bin/env python3
"""
Biological metrics comparison chart - grouped bar chart
Show the scores of each model in four dimensions: Cell Sep, DEG Pres, Marker, Total
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
DATASET_DIR = Path(__file__).parent
REPORTS_DIR = DATASET_DIR / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'

# Data (from biological_evaluation.json actual results)
models = ['Diffusion', 'DAE', 'VAE', 'CQN', 'MAGIC']
cell_sep = [57.64, 61.85, 58.17, 50.17, 44.35]
deg_pres = [47.67, 21.00, 22.38, 57.78, 41.58]
marker = [53.67, 53.40, 54.13, 58.68, 48.52]
total = [54.45, 51.15, 49.80, 54.25, 45.05]

# Color scheme (4 user-specified colors)
colors = {
    'Cell Sep': '#9284C1',      # Purple (R:146, G:132, B:193)
    'DEG Pres': '#6CBEC3',      # Cyan (R:108, G:190, B:195)
    'Marker': '#AAD7C8',        # Light green (R:170, G:215, B:200)
    'Total': '#619CD9'          # Blue (R:097, G:156, B:217)
}

# Set global font
plt.rcParams['font.size'] = 11
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'


def create_biological_comparison():
    """Create biological metrics comparison chart"""
    print("\n" + "="*80)
    print("📊 CREATING BIOLOGICAL METRICS COMPARISON FIGURE")
    print("="*80)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(models))
    width = 0.2  # Width of each bar
    
    # Draw 4 groups of bar charts
    bars1 = ax.bar(x - 1.5*width, cell_sep, width, label='Cell Separation',
                   color=colors['Cell Sep'], alpha=0.9, edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x - 0.5*width, deg_pres, width, label='DEG Preservation',
                   color=colors['DEG Pres'], alpha=0.9, edgecolor='black', linewidth=1.5)
    bars3 = ax.bar(x + 0.5*width, marker, width, label='Marker Recovery',
                   color=colors['Marker'], alpha=0.9, edgecolor='black', linewidth=1.5)
    bars4 = ax.bar(x + 1.5*width, total, width, label='Total Score',
                   color=colors['Total'], alpha=0.9, edgecolor='black', linewidth=2)
    
    # Add numerical labels (only displayed on Total)
    for i, (bar, val) in enumerate(zip(bars4, total)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
               f'{val:.2f}', ha='center', va='bottom', 
               fontsize=10, fontweight='bold', color='black')
    
    # Set axes
    ax.set_xlabel('Models', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score (0-100) ↑', fontsize=14, fontweight='bold')
    ax.set_title('Biological Metrics Comparison Across Models - PBMC68k Dataset', 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 80)
    ax.legend(loc='upper left', fontsize=11, framealpha=0.95, 
             edgecolor='black', fancybox=False, ncol=2)
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
    ax.tick_params(labelsize=11)
    
    # Beautify borders
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('black')
    
    # Save
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_file = FIGURES_DIR / 'Figure_Biological_Comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print("\n" + "="*80)
    print("✅ BIOLOGICAL METRICS COMPARISON FIGURE CREATED!")
    print("="*80)
    print(f"\n📁 Saved to: {output_file}")
    print(f"\n📊 Key insights:")
    print(f"  • Diffusion has the HIGHEST Total Score (54.45)")
    print(f"  • CQN achieves competitive Total Score (54.25)")
    print(f"  • DAE excels in Cell Separation (61.85) but weak in DEG Preservation (21.00)")
    print(f"  • CQN dominates in DEG Preservation (57.78) and Marker Recovery (58.68)")
    print(f"  • Diffusion shows BALANCED performance across all metrics")
    print(f"  • MAGIC has the lowest overall performance (45.05)")
    print(f"\n🎯 This figure highlights the trade-offs between different approaches!")


if __name__ == '__main__':
    create_biological_comparison()

