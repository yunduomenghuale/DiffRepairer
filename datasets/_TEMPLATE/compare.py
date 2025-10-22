import os
import numpy as np
import anndata as ad
import scanpy as sc
import subprocess
import json
from sklearn.linear_model import RidgeCV

from common.config import load_config, resolve_paths
from common.metrics import compute_metrics
from common.utils import save_json, ensure_dir

_DEFAULT_DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))


def run_scdiff(x_tr, y_tr, x_te, y_te, paths):
    """
    Runs the scDiff baseline model for denoising and imputation.

    This function prepares the data in the required AnnData format, saves it to
    a temporary file, invokes the scDiff model's main script via a subprocess,
    reads the imputed results, and computes the performance metrics.
    """
    print("Running scDiff baseline...")
    scdiff_dir = os.path.abspath(os.path.join(_DEFAULT_DATASET_DIR, '..', '..', 'baselines', 'scDiff'))
    temp_data_path = os.path.join(paths['processed'], 'temp_scdiff_data.h5ad')
    
    # 1. Prepare AnnData object
    n_train = x_tr.shape[0]
    n_test = x_te.shape[0]
    
    # Combine train (observed) and test (ground truth) for scDiff processing
    # The model needs the ground truth for the test set to evaluate against its masked version
    combined_x = np.vstack([x_tr, y_te])
    
    adata = ad.AnnData(combined_x)
    
    # Add required obs annotations
    adata.obs['split'] = ['train'] * n_train + ['test'] * n_test
    adata.obs['cell_type'] = 'unknown'
    adata.obs['batch'] = 0

    # Create masks. Train mask is all true. Test mask hides the values we want to predict.
    # Here, we assume the input x_te is the noisy version and y_te is clean.
    # scDiff's denoising task expects a mask to tell it what to predict.
    # We create a mask for the test set where observed values (x_te) are True, and zeros (to be imputed) are False.
    train_mask = np.ones_like(x_tr, dtype=bool)
    test_mask = x_te > 0 # A simple mask: impute the zeros.
    
    # We need to combine masks similar to data
    # The validation mask is not strictly needed if we follow their script's logic
    # which splits data, but here we provide masks directly.
    # So we'll create a dummy validation mask.
    combined_mask_train = np.vstack([train_mask, np.zeros_like(x_te, dtype=bool)])
    combined_mask_valid = np.zeros_like(combined_x, dtype=bool) # No validation set
    combined_mask_test = np.vstack([np.zeros_like(x_tr, dtype=bool), test_mask])

    adata.layers['train_mask'] = combined_mask_train
    adata.layers['valid_mask'] = combined_mask_valid
    adata.layers['test_mask'] = combined_mask_test
    
    print(f"Saving temporary data for scDiff to {temp_data_path}")
    adata.write_h5ad(temp_data_path, compression='gzip')

    # 2. Run scDiff via subprocess
    # We need a config file. We can create a temporary one or use a template.
    # For now, let's assume a pre-configured yaml exists or create one on the fly.
    config_path = os.path.join(scdiff_dir, 'configs', 'eval_denoising.yaml')
    output_dir = os.path.join(paths['reports'], 'scdiff_output')
    ensure_dir(output_dir)

    cmd = [
        'python', 'main.py',
        '-b', config_path,
        '--logdir', output_dir,
        '--postfix', 'compare_run',
        '--wandb_offline', 't',
        'data.params.train.params.fname=' + os.path.abspath(temp_data_path),
        'data.params.test.params.fname=' + os.path.abspath(temp_data_path),
        'lightning.trainer.max_epochs=1' # Keep it short for a test run
    ]
    
    print(f"Executing scDiff: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=scdiff_dir, check=True)

    # 3. Read results and compute metrics
    # The results are typically saved in the logdir. We need to find the output file.
    # This part is tricky as the output path can be complex.
    # Let's assume the output is a h5ad file in a subdirectory of output_dir.
    # We'll have to find the latest run's directory.
    
    try:
        # A simplified way to find the result file, might need adjustment
        run_dirs = [d for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))]
        latest_run_dir = sorted(run_dirs)[-1]
        result_dir_path = os.path.join(output_dir, latest_run_dir, 'imputed')
        result_files = [f for f in os.listdir(result_dir_path) if f.endswith('.h5ad')]
        result_file_path = os.path.join(result_dir_path, result_files[0])
        
        print(f"Reading scDiff results from {result_file_path}")
        result_adata = ad.read_h5ad(result_file_path)
        
        # The result adata should have the imputed values for the test set
        y_pred = result_adata.X[n_train:]
        
        # Clean up temporary file
        os.remove(temp_data_path)

        return compute_metrics(y_te, y_pred)
    except Exception as e:
        print(f"Error processing scDiff results: {e}")
        print("scDiff baseline failed. Returning empty metrics.")
        return {}


def main():
    dataset_dir = _DEFAULT_DATASET_DIR
    cfg = resolve_paths(load_config(os.path.abspath(os.path.join(dataset_dir, '..', '..', 'configs', 'config.yaml'))), dataset_dir)
    paths = cfg['paths']
    ensure_dir(paths['reports'])

    train_npz = os.path.join(paths['processed'], 'train.npz')
    test_npz = os.path.join(paths['processed'], 'test.npz')

    dstr = np.load(train_npz)
    x_tr, y_tr = dstr['x'], dstr['y']

    dsts = np.load(test_npz)
    x_te, y_te = dsts['x'], dsts['y']

    # id_metrics = compute_metrics(y_te, x_te)

    alphas = (0.1, 1.0, 10.0)
    ridge = RidgeCV(alphas=alphas, fit_intercept=True)
    y_pred = np.zeros_like(y_te)
    for g in range(y_tr.shape[1]):
        ridge.fit(x_tr, y_tr[:, g])
        y_pred[:, g] = ridge.predict(x_te)
    ridge_metrics = compute_metrics(y_te, y_pred)

    scdiff_metrics = run_scdiff(x_tr, y_tr, x_te, y_te, paths)

    out = {
        # 'identity': id_metrics,
        'ridge': ridge_metrics,
        'scdiff': scdiff_metrics,
    }
    save_json(out, os.path.join(paths['reports'], 'baselines.json'))
    print(out)


if __name__ == '__main__':
    main() 