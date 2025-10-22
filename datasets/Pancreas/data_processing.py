"""
Pancreas Dataset Processing Script  
Reads matrix.mtx format and generates train/val/test splits with simulated degradation
"""
import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.io as sio
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from common.config import load_config, resolve_paths
from common.utils import ensure_dir


def read_and_reconstruct_matrix_to_csv(dataset_dir: str):
    """Read matrix.mtx, genes.tsv, barcodes.tsv and reconstruct to clean_expression.csv"""
    raw_dir = os.path.join(dataset_dir, 'raw')
    
    # Read matrix
    mtx_path = os.path.join(raw_dir, 'matrix.mtx')
    print(f"Reading matrix from {mtx_path}...")
    
    # Load matrix directly with scipy
    matrix = sio.mmread(mtx_path)
    print(f"Matrix dimensions: {matrix.shape[0]} genes x {matrix.shape[1]} cells")
    
    # Convert to dense and transpose to (cells x genes)
    if sp.issparse(matrix):
        matrix_dense = matrix.toarray()
    else:
        matrix_dense = np.array(matrix)
    
    matrix_dense = matrix_dense.T
    
    # Read genes
    genes_path = os.path.join(raw_dir, 'genes.tsv')
    print(f"Reading genes from {genes_path}...")
    with open(genes_path, 'r') as f:
        gene_lines = f.readlines()
    
    gene_names = []
    for line in gene_lines:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            gene_names.append(parts[1])
        else:
            gene_names.append(parts[0])
    
    # Read barcodes
    barcodes_path = os.path.join(raw_dir, 'barcodes.tsv')
    print(f"Reading barcodes from {barcodes_path}...")
    with open(barcodes_path, 'r') as f:
        barcodes = [line.strip() for line in f.readlines()]
    
    print(f"Loaded {len(barcodes)} cells and {len(gene_names)} genes")
    
    # Create DataFrame
    clean_df = pd.DataFrame(matrix_dense, index=barcodes, columns=gene_names)
    clean_df.index.name = 'sample'
    
    # Save
    clean_path = os.path.join(raw_dir, 'clean_expression.csv')
    clean_df.to_csv(clean_path)
    print(f"Saved clean expression data to {clean_path}")
    
    return clean_df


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
    
    # Read or reconstruct clean expression
    if not os.path.exists(clean_path):
        clean_df = read_and_reconstruct_matrix_to_csv(dataset_dir)
    else:
        print(f"Reading existing clean expression from {clean_path}...")
        clean_df = pd.read_csv(clean_path, index_col=0)
    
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
    top_genes = gene_vars.nlargest(n_hvgs).index.tolist()
    clean_df = clean_df[top_genes]
    print(f"Selected {len(top_genes)} genes")
    
    # Simulate degradation
    clean = clean_df.values.astype(np.float32)
    
    # ⚠️ Pancreas is dense data (52% non-zero), no log1p transformation is needed
    # Log1p will cause information loss and reduce performance
    
    sim = cfg.get('simulate_degradation', {})
    degraded = simulate_degradation(
        clean,
        three_prime_bias_strength=float(sim.get('three_prime_bias_strength', 0.4)),
        dropout_rate=float(sim.get('dropout_rate', 0.25)),
        noise_std=float(sim.get('noise_std', 0.20)),
    )
    
    # Split data
    val_ratio = float(cfg['dataset'].get('val_ratio', 0.1))
    test_ratio = float(cfg['dataset'].get('test_ratio', 0.1))
    
    sample_names = clean_df.index.to_numpy()
    gene_names = clean_df.columns.to_numpy()
    idx = np.arange(clean.shape[0])
    
    # Check if stratification is possible
    unique, counts = np.unique(cell_type_ids, return_counts=True)
    min_count = counts.min()
    use_stratify = min_count >= 2  # Need at least 2 samples per class for stratification
    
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
    
    # Check if stratification is possible for val/test split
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
    Y_train_norm = (Y_train - gene_mean) / gene_std
    
    X_val_norm = (X_val - gene_mean) / gene_std
    Y_val_norm = (Y_val - gene_mean) / gene_std
    
    X_test_norm = (X_test - gene_mean) / gene_std
    Y_test_norm = (Y_test - gene_mean) / gene_std
    
    # Save processed data
    np.savez(os.path.join(paths['processed'], 'train.npz'), x=X_train_norm, y=Y_train_norm)
    np.savez(os.path.join(paths['processed'], 'val.npz'), x=X_val_norm, y=Y_val_norm)
    np.savez(os.path.join(paths['processed'], 'test.npz'), x=X_test_norm, y=Y_test_norm)
    
    # Save indices
    np.save(os.path.join(paths['processed'], 'train_idx.npy'), idx_train)
    np.save(os.path.join(paths['processed'], 'val_idx.npy'), idx_val)
    np.save(os.path.join(paths['processed'], 'test_idx.npy'), idx_test)
    
    # Save cell type IDs
    np.save(os.path.join(paths['processed'], 'train_cell_type_ids.npy'), ct_train)
    np.save(os.path.join(paths['processed'], 'val_cell_type_ids.npy'), ct_val)
    np.save(os.path.join(paths['processed'], 'test_cell_type_ids.npy'), ct_test)
    
    # Save metadata
    np.save(os.path.join(paths['processed'], 'gene_names.npy'), gene_names)
    np.save(os.path.join(paths['processed'], 'sample_names.npy'), sample_names)
    np.save(os.path.join(paths['processed'], 'cell_type_to_id.npy'), cell_type_to_id)
    np.savez(os.path.join(paths['processed'], 'stats.npz'),
             gene_mean=gene_mean.squeeze(),
             gene_std=gene_std.squeeze())
    
    print(f"\n{'='*60}")
    print("Data processing complete!")
    print(f"{'='*60}")
    print(f"Train: {X_train.shape[0]} samples")
    print(f"Val:   {X_val.shape[0]} samples")
    print(f"Test:  {X_test.shape[0]} samples")
    print(f"Genes: {X_train.shape[1]}")
    print(f"Cell types: {len(cell_type_to_id)}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
