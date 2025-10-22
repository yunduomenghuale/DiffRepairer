import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import GEOparse

from common.config import load_config, resolve_paths
from common.utils import ensure_dir

# Default config path and dataset directory (no command line arguments needed)
_DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'configs', 'config.yaml')
_DEFAULT_DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))

# You can modify the GEO dataset accession number to download here (if there is no local CSV in the raw directory)
_GEO_ACCESSION = os.environ.get('GEO_ID', 'GSE00000')  # Please replace with a real GSE number


def _download_geo_to_csv(dataset_dir: str, accession: str):
    raw_dir = os.path.join(dataset_dir, 'raw')
    ensure_dir(raw_dir)
    gse = GEOparse.get_GEO(geo=accession, destdir=raw_dir, annotate_gpl=True)
    # Example only: try to extract expression matrix from Series Matrix
    # Different GEO data formats vary, here we provide a general fallback: take the VALUE column of all samples and align them by common genes.
    expr_list = []
    common_genes = None
    for gsm_name, gsm in gse.gsms.items():
        if 'VALUE' in gsm.table.columns and 'ID_REF' in gsm.table.columns:
            df = gsm.table[['ID_REF', 'VALUE']].rename(columns={'ID_REF': 'gene', 'VALUE': gsm_name})
            df = df.dropna()
            if common_genes is None:
                common_genes = set(df['gene'].values.tolist())
                expr_list.append(df)
            else:
                common_genes &= set(df['gene'].values.tolist())
                expr_list.append(df)
    if not expr_list or not common_genes:
        raise RuntimeError('Unable to extract standard expression matrix from GEO, please prepare raw/clean_expression.csv manually')
    # Intersect genes and concatenate
    genes = sorted(list(common_genes))
    merged = None
    for df in expr_list:
        df2 = df[df['gene'].isin(genes)].set_index('gene')
        if merged is None:
            merged = df2
        else:
            merged = merged.join(df2, how='inner')
    # Transpose to samples x genes
    clean_df = merged.T
    clean_df.index.name = 'sample'
    clean_df.to_csv(os.path.join(raw_dir, 'clean_expression.csv'))


def simulate_degradation(clean: np.ndarray, three_prime_bias_strength: float, dropout_rate: float, noise_std: float) -> np.ndarray:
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
    dataset_dir = _DEFAULT_DATASET_DIR
    cfg = resolve_paths(load_config(os.path.abspath(os.path.join(dataset_dir, '..', '..', 'configs', 'config.yaml'))), dataset_dir)
    paths = cfg['paths']
    ensure_dir(paths['processed'])

    raw_dir = os.path.join(dataset_dir, 'raw')
    clean_path = os.path.join(raw_dir, 'clean_expression.csv')
    degraded_path = os.path.join(raw_dir, 'degraded_expression.csv')

    # If no local clean, try GEO download
    if not os.path.exists(clean_path):
        try:
            _download_geo_to_csv(dataset_dir, _GEO_ACCESSION)
        except Exception as e:
            raise RuntimeError(f'GEO download/parsing failed, please provide raw/clean_expression.csv manually. Error: {e}')

    clean_df = pd.read_csv(clean_path, index_col=0)
    if os.path.exists(degraded_path):
        degraded_df = pd.read_csv(degraded_path, index_col=0)
        inter_cols = [c for c in clean_df.columns if c in degraded_df.columns]
        clean_df = clean_df[inter_cols]
        degraded_df = degraded_df[inter_cols]
        clean = clean_df.values.astype(np.float32)
        degraded = degraded_df.values.astype(np.float32)
    else:
        clean = clean_df.values.astype(np.float32)
        sim = cfg.get('simulate_degradation', {})
        degraded = simulate_degradation(
            clean,
            three_prime_bias_strength=float(sim.get('three_prime_bias_strength', 0.4)),
            dropout_rate=float(sim.get('dropout_rate', 0.05)),
            noise_std=float(sim.get('noise_std', 0.05)),
        )

    val_ratio = float(cfg['dataset'].get('val_ratio', 0.1))
    test_ratio = float(cfg['dataset'].get('test_ratio', 0.1))
    X_train, X_tmp, Y_train, Y_tmp = train_test_split(degraded, clean, test_size=val_ratio + test_ratio, random_state=42)
    rel = test_ratio / (val_ratio + test_ratio) if (val_ratio + test_ratio) > 0 else 0.0
    X_val, X_test, Y_val, Y_test = train_test_split(X_tmp, Y_tmp, test_size=rel, random_state=42)

    gene_mean = Y_train.mean(axis=0, keepdims=True)
    gene_std = Y_train.std(axis=0, keepdims=True) + 1e-6
    def norm(a):
        return (a - gene_mean) / gene_std

    X_train_n, Y_train_n = norm(X_train), norm(Y_train)
    X_val_n, Y_val_n = norm(X_val), norm(Y_val)
    X_test_n, Y_test_n = norm(X_test), norm(Y_test)

    np.savez(os.path.join(paths['processed'], 'train.npz'), x=X_train_n, y=Y_train_n)
    np.savez(os.path.join(paths['processed'], 'val.npz'), x=X_val_n, y=Y_val_n)
    np.savez(os.path.join(paths['processed'], 'test.npz'), x=X_test_n, y=Y_test_n)

    print('Saved processed: train/val/test to', paths['processed'])


if __name__ == '__main__':
    main() 