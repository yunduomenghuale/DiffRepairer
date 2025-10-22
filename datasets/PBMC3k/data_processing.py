"""
PBMC3k Dataset Processing Script
Reads processed data and generates train/val/test splits with simulated degradation
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from common.config import load_config, resolve_paths
from common.utils import ensure_dir


def simulate_degradation(clean: np.ndarray, three_prime_bias_strength: float, dropout_rate: float, noise_std: float) -> np.ndarray:
    """Simulate degradation with 3' bias, dropout, and noise"""
    num_genes = clean.shape[1]
    w = np.linspace(1.0, 1.0 - three_prime_bias_strength, num_genes, dtype=np.float32)[None, :]
    x = clean * w
    if dropout_rate > 0:
        mask = (np.random.rand(*x.shape) > dropout_rate).astype(np.float32)
        x = x * mask
    if noise_std > 0:
        x = x + np.random.normal(0.0, noise_std, size=x.shape).astype(np.float32)
    x = np.clip(x, a_min=0.0, a_max=None)
    return x


def main():
    dataset_dir = os.path.abspath(os.path.dirname(__file__))
    cfg = resolve_paths(
        load_config(os.path.join(dataset_dir, '..', '..', 'configs', 'config.yaml')),
        dataset_dir
    )
    paths = cfg['paths']
    ensure_dir(paths['processed'])
    
    raw_dir = os.path.join(dataset_dir, 'raw')
    clean_path = os.path.join(raw_dir, 'clean_expression.csv')
    
    print(f"Reading clean expression from {clean_path}...")
    clean_df = pd.read_csv(clean_path, index_col=0)
    print(f"Loaded expression matrix: {clean_df.shape[0]} cells x {clean_df.shape[1]} genes")
    
    # Read cell types
    cell_type_path = os.path.join(raw_dir, 'cell_type.tsv')
    if os.path.exists(cell_type_path):
        with open(cell_type_path, 'r') as f:
            cell_type_labels = [line.strip() for line in f.readlines()]
        
        # Create cell type to ID mapping
        unique_types = sorted(set(cell_type_labels))
        cell_type_to_id = {ct: i for i, ct in enumerate(unique_types)}
        cell_type_ids = np.array([cell_type_to_id[ct] for ct in cell_type_labels], dtype=np.int32)
        
        print(f"Found {len(unique_types)} unique cell types: {unique_types}")
    else:
        print("No cell_type.tsv found, using single cell type")
        cell_type_ids = np.zeros(len(clean_df), dtype=np.int32)
        cell_type_to_id = {'type0': 0}
    
    # Select highly variable genes
    hvg_cfg = cfg.get('highly_variable_genes', {})
    n_hvgs = int(hvg_cfg.get('n_top_genes', 5000))
    
    print(f"\nSelecting top {n_hvgs} highly variable genes...")
    gene_vars = clean_df.var(axis=0)
    top_genes = gene_vars.nlargest(min(n_hvgs, len(gene_vars))).index.tolist()
    clean_df = clean_df[top_genes]
    print(f"Selected {len(top_genes)} genes")
    
    # Simulate degradation
    clean = clean_df.values.astype(np.float32)
    sim = cfg.get('simulate_degradation', {})
    degraded = simulate_degradation(
        clean,
        three_prime_bias_strength=float(sim.get('three_prime_bias_strength', 0.4)),
        dropout_rate=float(sim.get('dropout_rate', 0.25)),
        noise_std=float(sim.get('noise_std', 0.20)),
    )
    
    print(f"\nDegradation statistics:")
    print(f"  Clean - mean: {clean.mean():.4f}, std: {clean.std():.4f}")
    print(f"  Degraded - mean: {degraded.mean():.4f}, std: {degraded.std():.4f}")
    print(f"  Clean zeros: {(clean == 0).sum() / clean.size * 100:.2f}%")
    print(f"  Degraded zeros: {(degraded == 0).sum() / degraded.size * 100:.2f}%")
    
    # Split data
    val_ratio = float(cfg['dataset'].get('val_ratio', 0.1))
    test_ratio = float(cfg['dataset'].get('test_ratio', 0.1))
    
    sample_names = clean_df.index.to_numpy()
    gene_names = clean_df.columns.to_numpy()
    idx = np.arange(clean.shape[0])
    
    # Check if stratification is possible
    unique, counts = np.unique(cell_type_ids, return_counts=True)
    min_count = counts.min()
    use_stratify = min_count >= 2
    
    print(f"\nSplitting data (val={val_ratio}, test={test_ratio})...")
    print(f"Cell type counts: min={min_count}, max={counts.max()}")
    
    # Train/temp split
    if use_stratify:
        X_train, X_tmp, Y_train, Y_tmp, idx_train, idx_tmp, ct_train, ct_tmp = train_test_split(
            degraded, clean, idx, cell_type_ids,
            test_size=val_ratio + test_ratio,
            random_state=42,
            stratify=cell_type_ids
        )
    else:
        print(f"Warning: Some cell types have < 2 samples. Using random split without stratification.")
        X_train, X_tmp, Y_train, Y_tmp, idx_train, idx_tmp, ct_train, ct_tmp = train_test_split(
            degraded, clean, idx, cell_type_ids,
            test_size=val_ratio + test_ratio,
            random_state=42
        )
    
    # Val/test split
    rel = test_ratio / (val_ratio + test_ratio) if (val_ratio + test_ratio) > 0 else 0.0
    
    unique_tmp, counts_tmp = np.unique(ct_tmp, return_counts=True)
    use_stratify_tmp = counts_tmp.min() >= 2
    
    if use_stratify_tmp:
        X_val, X_test, Y_val, Y_test, idx_val, idx_test, ct_val, ct_test = train_test_split(
            X_tmp, Y_tmp, idx_tmp, ct_tmp,
            test_size=rel,
            random_state=42,
            stratify=ct_tmp
        )
    else:
        print(f"Warning: Some cell types in val/test have < 2 samples. Using random split.")
        X_val, X_test, Y_val, Y_test, idx_val, idx_test, ct_val, ct_test = train_test_split(
            X_tmp, Y_tmp, idx_tmp, ct_tmp,
            test_size=rel,
            random_state=42
        )
    
    # Standardization (z-score per gene)
    gene_mean = Y_train.mean(axis=0, keepdims=True)
    gene_std = Y_train.std(axis=0, keepdims=True) + 1e-6
    
    X_train_norm = (X_train - gene_mean) / gene_std
    X_val_norm = (X_val - gene_mean) / gene_std
    X_test_norm = (X_test - gene_mean) / gene_std
    
    Y_train_norm = (Y_train - gene_mean) / gene_std
    Y_val_norm = (Y_val - gene_mean) / gene_std
    Y_test_norm = (Y_test - gene_mean) / gene_std
    
    # Save splits
    processed_dir = paths['processed']
    np.savez(os.path.join(processed_dir, 'train.npz'), x=X_train_norm, y=Y_train_norm)
    np.savez(os.path.join(processed_dir, 'val.npz'), x=X_val_norm, y=Y_val_norm)
    np.savez(os.path.join(processed_dir, 'test.npz'), x=X_test_norm, y=Y_test_norm)
    
    # Save metadata
    np.savez(os.path.join(processed_dir, 'stats.npz'), 
             gene_mean=gene_mean.squeeze(), 
             gene_std=gene_std.squeeze())
    np.save(os.path.join(processed_dir, 'gene_names.npy'), gene_names)
    np.save(os.path.join(processed_dir, 'sample_names.npy'), sample_names)
    
    # Save cell type info
    np.save(os.path.join(processed_dir, 'train_idx.npy'), idx_train)
    np.save(os.path.join(processed_dir, 'val_idx.npy'), idx_val)
    np.save(os.path.join(processed_dir, 'test_idx.npy'), idx_test)
    
    np.save(os.path.join(processed_dir, 'train_cell_type_ids.npy'), ct_train)
    np.save(os.path.join(processed_dir, 'val_cell_type_ids.npy'), ct_val)
    np.save(os.path.join(processed_dir, 'test_cell_type_ids.npy'), ct_test)
    
    np.save(os.path.join(processed_dir, 'cell_type_to_id.npy'), cell_type_to_id)
    
    print("\n" + "="*80)
    print("Data processing complete!")
    print("="*80)
    print(f"\nTrain: {X_train_norm.shape[0]} samples x {X_train_norm.shape[1]} genes")
    print(f"Val:   {X_val_norm.shape[0]} samples x {X_val_norm.shape[1]} genes")
    print(f"Test:  {X_test_norm.shape[0]} samples x {X_test_norm.shape[1]} genes")
    print(f"Cell types: {len(cell_type_to_id)}")
    print(f"\nFiles saved to: {processed_dir}")


if __name__ == '__main__':
    main()

