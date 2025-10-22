"""
Unified evaluation script: run all evaluation tasks
Including:
1. Diffusion model evaluation (metrics.json)
2. DAE baseline evaluation
3. VAE baseline evaluation
4. CQN baseline evaluation (cqn_metrics.json)
5. MAGIC baseline evaluation
6. DEG downstream task analysis (deg_analysis_report.json)
7. Comprehensive comparison report
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import scanpy as sc
import anndata as ad
import json
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_squared_error, precision_recall_curve, auc, 
    roc_auc_score, f1_score, average_precision_score
)

sys.path.append('../..')
from common.config import load_config, resolve_paths
from common.data import ExpressionPairWithCellTypeDataset
from common.utils import save_json
from common.diffusion import DDPM
from datasets.Pancreas.data_processing import simulate_degradation

# Import baseline model
import importlib.util
spec = importlib.util.spec_from_file_location(
    "train_baselines", 
    os.path.join(os.path.dirname(__file__), 'train_baselines.py')
)
train_baselines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_baselines)

DATASET_DIR = os.path.dirname(__file__)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ============================================================================
# Part 1: Diffusion Model Evaluation (Diffusion Model)
# ============================================================================

def compute_comprehensive_metrics(y_true, y_pred, y_true_norm, y_pred_norm):
    """Calculate comprehensive evaluation metrics"""
    # Basic metrics (in de-normalized TPM space)
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = np.sqrt(mse)
    
    # Correlation metrics
    pearson = float(pearsonr(y_true.flatten(), y_pred.flatten())[0])
    spearman = float(spearmanr(y_true.flatten(), y_pred.flatten())[0])
    
    # R2 score
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = float(1 - (ss_res / (ss_tot + 1e-10)))
    
    # Correlation per sample
    sample_pearson = []
    sample_spearman = []
    for i in range(y_true.shape[0]):
        try:
            sample_pearson.append(pearsonr(y_true[i], y_pred[i])[0])
            sample_spearman.append(spearmanr(y_true[i], y_pred[i])[0])
        except:
            pass
    
    avg_sample_pearson = float(np.mean([p for p in sample_pearson if not np.isnan(p)]))
    avg_sample_spearman = float(np.mean([s for s in sample_spearman if not np.isnan(s)]))
    median_sample_pearson = float(np.median([p for p in sample_pearson if not np.isnan(p)]))
    median_sample_spearman = float(np.median([s for s in sample_spearman if not np.isnan(s)]))
    
    # Correlation per gene
    gene_pearson = []
    gene_spearman = []
    for j in range(y_true.shape[1]):
        try:
            gene_pearson.append(pearsonr(y_true[:, j], y_pred[:, j])[0])
            gene_spearman.append(spearmanr(y_true[:, j], y_pred[:, j])[0])
        except:
            pass
    
    avg_gene_pearson = float(np.mean([p for p in gene_pearson if not np.isnan(p)]))
    avg_gene_spearman = float(np.mean([s for s in gene_spearman if not np.isnan(s)]))
    
    # PR-AUC and ROC-AUC (TPM > 1 threshold)
    try:
        y_true_bin = (y_true > 1.0).astype(int).ravel()
        y_pred_flat = y_pred.ravel()
        
        # Sample to speed up calculation
        max_samples = 100000
        if len(y_true_bin) > max_samples:
            indices = np.random.choice(len(y_true_bin), max_samples, replace=False)
            y_true_bin = y_true_bin[indices]
            y_pred_flat = y_pred_flat[indices]
        
        precision, recall, _ = precision_recall_curve(y_true_bin, y_pred_flat)
        pr_auc_tpm1 = float(auc(recall, precision))
        roc_auc_tpm1 = float(roc_auc_score(y_true_bin, y_pred_flat))
        
        # Best F1 threshold
        thresholds = np.linspace(0, y_pred_flat.max(), 50)
        f1_scores = [f1_score(y_true_bin, (y_pred_flat > t).astype(int), zero_division=0) for t in thresholds]
        best_idx = np.argmax(f1_scores)
        best_f1_tpm1 = float(f1_scores[best_idx])
        best_thr_tpm1 = float(thresholds[best_idx])
    except Exception as e:
        print(f"Warning: PR-AUC calculation failed: {e}")
        pr_auc_tpm1 = float('nan')
        roc_auc_tpm1 = float('nan')
        best_f1_tpm1 = float('nan')
        best_thr_tpm1 = float('nan')
    
    return {
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'pearson': pearson,
        'spearman': spearman,
        'r2': r2,
        'avg_sample_pearson': avg_sample_pearson,
        'avg_sample_spearman': avg_sample_spearman,
        'median_sample_pearson': median_sample_pearson,
        'median_sample_spearman': median_sample_spearman,
        'avg_gene_pearson': avg_gene_pearson,
        'avg_gene_spearman': avg_gene_spearman,
        'pr_auc_tpm1': pr_auc_tpm1,
        'roc_auc_tpm1': roc_auc_tpm1,
        'best_f1_tpm1': best_f1_tpm1,
        'best_thr_tpm1': best_thr_tpm1,
    }


def evaluate_diffusion_model(cfg):
    """Evaluate the diffusion model"""
    print("\n" + "="*80)
    print("📊 [1/3] Evaluating Diffusion Model")
    print("="*80)
    
    paths = cfg['paths']
    
    # Load test data
    test_npz = os.path.join(paths['processed'], 'test.npz')
    test_ct = os.path.join(paths['processed'], 'test_cell_type_ids.npy')
    ds = ExpressionPairWithCellTypeDataset(test_npz, test_ct)
    
    print(f"Test set size: {len(ds)}")
    print(f"Cell type IDs: [{ds.cell_type_ids.min()}, {ds.cell_type_ids.max()}]")
    
    # Load statistics
    stats = np.load(os.path.join(paths['processed'], 'stats.npz'))
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    # Load cell type information
    ct_to_id_path = os.path.join(paths['processed'], 'cell_type_to_id.npy')
    if os.path.exists(ct_to_id_path):
        ct_to_id = np.load(ct_to_id_path, allow_pickle=True).item()
        num_cell_types = len(ct_to_id)
    else:
        num_cell_types = 1
    
    # Load model
    ckpt_path = os.path.join(paths['checkpoints'], 'best.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(paths['checkpoints'], 'last.pt')
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    print(f"Using device: {DEVICE}")
    
    # Create model config and set num_cell_types
    model_cfg = ckpt.get('cfg', {}).get('model', {}).copy()
    model_cfg['num_cell_types'] = num_cell_types
    
    ddpm = DDPM(
        dim=int(ckpt['dim']), 
        device=DEVICE,
        model_cfg=model_cfg,
        prediction_type=cfg['training'].get('prediction_type', 'x0')
    )
    ddpm.model.load_state_dict(ckpt['state_dict'])
    ddpm.model.eval()
    
    print(f"Model: {type(ddpm.model).__name__}")
    print(f"Prediction type: {ddpm.prediction_type}")
    
    # Prediction
    x_deg = torch.from_numpy(ds.x).to(DEVICE)
    cell_type_ids = torch.from_numpy(ds.cell_type_ids).to(DEVICE)
    
    with torch.no_grad():
        preds = []
        for i in tqdm(range(0, x_deg.shape[0], 128), desc="Predicting"):
            cond = x_deg[i:i+128]
            ct_id = cell_type_ids[i:i+128]
            
            y_hat = ddpm.sample(
                shape=cond.shape, 
                condition=cond,
                cell_type_id=ct_id,
                use_ddim=True,
                ddim_steps=50,
                ddim_eta=0.0
            )
            preds.append(y_hat.cpu())
        
        preds_norm = torch.cat(preds, dim=0).numpy()
    
    # De-normalize and ensure non-negative (TPM counts should be non-negative)
    y_true_denorm = np.clip(ds.y * gene_std + gene_mean, 0, None)
    y_pred_denorm = np.clip(preds_norm * gene_std + gene_mean, 0, None)
    
    # Calculate metrics
    metrics = compute_comprehensive_metrics(y_true_denorm, y_pred_denorm, ds.y, preds_norm)
    
    # Save results
    save_json(metrics, os.path.join(paths['reports'], 'metrics.json'))
    np.savez(
        os.path.join(paths['reports'], 'predictions.npz'),
        y_true=y_true_denorm,
        y_pred=y_pred_denorm,
        cell_type_ids=ds.cell_type_ids
    )
    
    # Save predictions in normalized space (for generating charts)
    np.save(os.path.join(paths['reports'], 'diffusion_predictions.npy'), preds_norm)
    
    print("\n✅ Diffusion Model Evaluation Complete")
    print(f"  MSE:     {metrics['mse']:.4f}")
    print(f"  Pearson: {metrics['pearson']:.4f}")
    print(f"  PR-AUC:  {metrics['pr_auc_tpm1']:.4f}")
    
    return metrics


# ============================================================================
# Part 2: CQN Baseline Evaluation (Quantile Normalization)
# ============================================================================

def baseline_cqn_like(x_tr, y_tr, x_te, gene_mean, gene_std):
    """CQN-like quantile normalization"""
    # De-normalize
    x_tr_tpm = x_tr * gene_std + gene_mean
    y_tr_tpm = y_tr * gene_std + gene_mean
    x_te_tpm = x_te * gene_std + gene_mean
    
    # Calculate reference quantiles
    ref_sorted = np.sort(y_tr_tpm, axis=1).mean(axis=0)
    
    # Quantile matching for the test set
    x_te_qn = np.empty_like(x_te_tpm)
    for i in range(x_te_tpm.shape[0]):
        order = np.argsort(x_te_tpm[i])
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(order.size)
        x_te_qn[i] = ref_sorted[inv_order]
    
    # Re-normalize
    return (x_te_qn - gene_mean) / (gene_std + 1e-6)


def evaluate_cqn_baseline(cfg):
    """Evaluate CQN baseline"""
    print("\n" + "="*80)
    print("📊 [2/3] Evaluating CQN Baseline")
    print("="*80)
    
    # Load data
    train_data = np.load(os.path.join(cfg['paths']['processed'], 'train.npz'))
    test_data = np.load(os.path.join(cfg['paths']['processed'], 'test.npz'))
    
    x_train = train_data['x']
    y_train = train_data['y']
    x_test = test_data['x']
    y_test = test_data['y']
    
    stats = np.load(os.path.join(cfg['paths']['processed'], 'stats.npz'))
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    print(f"Train set: {x_train.shape[0]} samples")
    print(f"Test set: {x_test.shape[0]} samples")
    
    # Apply CQN
    print("Applying CQN normalization...")
    y_pred_norm = baseline_cqn_like(x_train, y_train, x_test, gene_mean, gene_std)
    
    # De-normalize
    y_true_denorm = y_test * gene_std + gene_mean
    y_pred_denorm = y_pred_norm * gene_std + gene_mean
    
    # Calculate metrics
    mse = mean_squared_error(y_true_denorm.flatten(), y_pred_denorm.flatten())
    mae = np.mean(np.abs(y_true_denorm - y_pred_denorm))
    rmse = np.sqrt(mse)
    
    pearson, _ = pearsonr(y_true_denorm.flatten(), y_pred_denorm.flatten())
    spearman, _ = spearmanr(y_true_denorm.flatten(), y_pred_denorm.flatten())
    
    # Sample-level correlation
    sample_pearson = []
    for i in range(y_true_denorm.shape[0]):
        if y_true_denorm[i].std() > 1e-6 and y_pred_denorm[i].std() > 1e-6:
            pr, _ = pearsonr(y_true_denorm[i], y_pred_denorm[i])
            if not np.isnan(pr):
                sample_pearson.append(pr)
    
    avg_sample_pearson = np.mean(sample_pearson) if sample_pearson else 0.0
    
    # PR-AUC and F1
    y_true_binary = (y_true_denorm > 1.0).astype(int).flatten()
    y_pred_flat = y_pred_denorm.flatten()
    
    precision, recall, _ = precision_recall_curve(y_true_binary, y_pred_flat)
    pr_auc = auc(recall, precision)
    
    # F1 Score with TPM > 1 threshold
    y_pred_binary = (y_pred_denorm > 1.0).astype(int).flatten()
    f1_tpm1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
    
    metrics = {
        'mse': float(mse),
        'mae': float(mae),
        'rmse': float(rmse),
        'pearson': float(pearson),
        'spearman': float(spearman),
        'avg_sample_pearson': float(avg_sample_pearson),
        'pr_auc_tpm1': float(pr_auc),
        'f1_tpm1': float(f1_tpm1)
    }
    
    # Save
    save_json(metrics, os.path.join(cfg['paths']['reports'], 'cqn_metrics.json'))
    
    # Save predictions in normalized space (for generating charts)
    np.save(os.path.join(cfg['paths']['reports'], 'cqn_predictions.npy'), y_pred_norm)
    
    print("\n✅ CQN Baseline Evaluation Complete")
    print(f"  MSE:     {metrics['mse']:.4f}")
    print(f"  Pearson: {metrics['pearson']:.4f}")
    print(f"  PR-AUC:  {metrics['pr_auc_tpm1']:.4f}")
    
    return metrics


# ============================================================================
# Part 3: DAE Baseline Evaluation (Denoising Autoencoder)
# ============================================================================

def evaluate_dae_baseline(cfg):
    """Evaluate DAE baseline"""
    print("\n" + "="*80)
    print("📊 [3/6] Evaluating DAE Baseline")
    print("="*80)
    
    # Load test data
    test_npz = os.path.join(cfg['paths']['processed'], 'test.npz')
    test_ct = os.path.join(cfg['paths']['processed'], 'test_cell_type_ids.npy')
    ds = ExpressionPairWithCellTypeDataset(test_npz, test_ct)
    
    # Load statistics
    stats = np.load(os.path.join(cfg['paths']['processed'], 'stats.npz'))
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    # Load DAE model
    ckpt_path = os.path.join(cfg['paths']['checkpoints'], 'dae_best.pt')
    if not os.path.exists(ckpt_path):
        print(f"  ⚠️  DAE checkpoint not found: {ckpt_path}")
        return None
    
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = train_baselines.DenoisingAutoencoder(input_dim=ds.x.shape[1]).to(DEVICE)
    
    try:
        model.load_state_dict(ckpt['state_dict'])
    except Exception as e:
        print(f"  ⚠️  Error loading DAE model: {e}")
        return None
    
    model.eval()
    
    print(f"Test set size: {len(ds)}")
    
    # Prediction
    x_deg = torch.from_numpy(ds.x).float().to(DEVICE)
    with torch.no_grad():
        preds = []
        for i in tqdm(range(0, x_deg.shape[0], 128), desc="Predicting"):
            batch = x_deg[i:i+128]
            y_hat = model(batch)
            preds.append(y_hat.cpu())
        preds_norm = torch.cat(preds, dim=0).numpy()
    
    # De-normalize and ensure non-negative (TPM counts should be non-negative)
    y_true_denorm = np.clip(ds.y * gene_std + gene_mean, 0, None)
    y_pred_denorm = np.clip(preds_norm * gene_std + gene_mean, 0, None)
    
    # Calculate metrics
    metrics = compute_comprehensive_metrics(y_true_denorm, y_pred_denorm, ds.y, preds_norm)
    
    # Save results
    save_json(metrics, os.path.join(cfg['paths']['reports'], 'dae_metrics.json'))
    
    # Save predictions in normalized space (for generating charts)
    np.save(os.path.join(cfg['paths']['reports'], 'dae_predictions.npy'), preds_norm)
    
    print("\n✅ DAE Baseline Evaluation Complete")
    print(f"  MSE:     {metrics['mse']:.4f}")
    print(f"  Pearson: {metrics['pearson']:.4f}")
    print(f"  PR-AUC:  {metrics['pr_auc_tpm1']:.4f}")
    
    return metrics


# ============================================================================
# Part 4: VAE Baseline Evaluation (Variational Autoencoder)
# ============================================================================

def evaluate_vae_baseline(cfg):
    """Evaluate VAE baseline"""
    print("\n" + "="*80)
    print("📊 [4/6] Evaluating VAE Baseline")
    print("="*80)
    
    # Load test data
    test_npz = os.path.join(cfg['paths']['processed'], 'test.npz')
    test_ct = os.path.join(cfg['paths']['processed'], 'test_cell_type_ids.npy')
    ds = ExpressionPairWithCellTypeDataset(test_npz, test_ct)
    
    # Load statistics
    stats = np.load(os.path.join(cfg['paths']['processed'], 'stats.npz'))
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    # Load VAE model
    ckpt_path = os.path.join(cfg['paths']['checkpoints'], 'vae_best.pt')
    if not os.path.exists(ckpt_path):
        print(f"  ⚠️  VAE checkpoint not found: {ckpt_path}")
        return None
    
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = train_baselines.VAE(input_dim=ds.x.shape[1]).to(DEVICE)
    
    try:
        model.load_state_dict(ckpt['state_dict'])
    except Exception as e:
        print(f"  ⚠️  Error loading VAE model: {e}")
        return None
    
    model.eval()
    
    print(f"Test set size: {len(ds)}")
    
    # Prediction
    x_deg = torch.from_numpy(ds.x).float().to(DEVICE)
    with torch.no_grad():
        preds = []
        for i in tqdm(range(0, x_deg.shape[0], 128), desc="Predicting"):
            batch = x_deg[i:i+128]
            y_hat, _, _ = model(batch)
            preds.append(y_hat.cpu())        
        preds_norm = torch.cat(preds, dim=0).numpy()
    
    # De-normalize and ensure non-negative (TPM counts should be non-negative)
    y_true_denorm = np.clip(ds.y * gene_std + gene_mean, 0, None)
    y_pred_denorm = np.clip(preds_norm * gene_std + gene_mean, 0, None)
    
    # Calculate metrics
    metrics = compute_comprehensive_metrics(y_true_denorm, y_pred_denorm, ds.y, preds_norm)
    
    # Save results
    save_json(metrics, os.path.join(cfg['paths']['reports'], 'vae_metrics.json'))
    
    # Save predictions in normalized space (for generating charts)
    np.save(os.path.join(cfg['paths']['reports'], 'vae_predictions.npy'), preds_norm)
    
    print("\n✅ VAE Baseline Evaluation Complete")
    print(f"  MSE:     {metrics['mse']:.4f}")
    print(f"  Pearson: {metrics['pearson']:.4f}")
    print(f"  PR-AUC:  {metrics['pr_auc_tpm1']:.4f}")
    
    return metrics


# ============================================================================
# Part 5: MAGIC Baseline Evaluation (KNN Smoothing)
# ============================================================================

def evaluate_magic_baseline(cfg):
    """Evaluate MAGIC baseline (simplified: use smoothed mean)"""
    print("\n" + "="*80)
    print("📊 [5/6] Evaluating MAGIC-like Baseline")
    print("="*80)
    
    # Load data
    test_data = np.load(os.path.join(cfg['paths']['processed'], 'test.npz'))
    x_test = test_data['x']
    y_test = test_data['y']
    
    stats = np.load(os.path.join(cfg['paths']['processed'], 'stats.npz'))
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    print(f"Test set: {x_test.shape[0]} samples")
    
    # MAGIC-like imputation: simple KNN smoothing
    print("Applying MAGIC-like smoothing (KNN)...")
    from sklearn.neighbors import NearestNeighbors
    
    k = 10  # Use 10 nearest neighbors
    nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(x_test)
    distances, indices = nbrs.kneighbors(x_test)
    
    # Use KNN smoothing
    y_pred_norm = np.zeros_like(x_test)
    for i in range(x_test.shape[0]):
        # Take the k nearest neighbors (excluding self)
        neighbors = indices[i, 1:]
        # Weighted average (closer neighbors have higher weight)
        weights = 1.0 / (distances[i, 1:] + 1e-6)
        weights = weights / weights.sum()
        y_pred_norm[i] = (x_test[neighbors].T @ weights)
    
    # De-normalize
    y_true_denorm = y_test * gene_std + gene_mean
    y_pred_denorm = y_pred_norm * gene_std + gene_mean
    
    # Calculate metrics
    mse = mean_squared_error(y_true_denorm.flatten(), y_pred_denorm.flatten())
    mae = np.mean(np.abs(y_true_denorm - y_pred_denorm))
    rmse = np.sqrt(mse)
    
    pearson, _ = pearsonr(y_true_denorm.flatten(), y_pred_denorm.flatten())
    spearman, _ = spearmanr(y_true_denorm.flatten(), y_pred_denorm.flatten())
    
    # PR-AUC
    y_true_binary = (y_true_denorm > 1.0).astype(int).flatten()
    y_pred_flat = y_pred_denorm.flatten()
    
    precision, recall, _ = precision_recall_curve(y_true_binary, y_pred_flat)
    pr_auc = auc(recall, precision)
    
    y_pred_binary = (y_pred_denorm > 1.0).astype(int).flatten()
    f1_tpm1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
    
    metrics = {
        'mse': float(mse),
        'mae': float(mae),
        'rmse': float(rmse),
        'pearson': float(pearson),
        'spearman': float(spearman),
        'pr_auc_tpm1': float(pr_auc),
        'f1_tpm1': float(f1_tpm1)
    }
    
    # Save
    save_json(metrics, os.path.join(cfg['paths']['reports'], 'magic_metrics.json'))
    
    # Save predictions in normalized space (for generating charts)
    np.save(os.path.join(cfg['paths']['reports'], 'magic_predictions.npy'), y_pred_norm)
    
    print("\n✅ MAGIC-like Baseline Evaluation Complete")
    print(f"  MSE:     {metrics['mse']:.4f}")
    print(f"  Pearson: {metrics['pearson']:.4f}")
    print(f"  PR-AUC:  {metrics['pr_auc_tpm1']:.4f}")
    
    return metrics


# ============================================================================
# Part 6: DEG Downstream Task Evaluation (Downstream Task Evaluation)
# ============================================================================

def perform_deg(adata: ad.AnnData, group1: str, group2: str) -> pd.DataFrame:
    """Perform DEG analysis"""
    sc.tl.rank_genes_groups(
        adata, 
        groupby='cell_type', 
        groups=[group1], 
        reference=group2, 
        method='t-test',
        n_genes=adata.shape[1]
    )
    result = pd.DataFrame({
        'names': adata.uns['rank_genes_groups']['names'][group1],
        'logfoldchanges': adata.uns['rank_genes_groups']['logfoldchanges'][group1],
        'pvals_adj': adata.uns['rank_genes_groups']['pvals_adj'][group1],
    })
    return result.set_index('names')


def compare_deg_results(ground_truth: pd.DataFrame, query: pd.DataFrame, n_top: int) -> dict:
    """Compare DEG results"""
    gt_genes = set(ground_truth.head(n_top).index)
    query_genes = set(query.head(n_top).index)
    
    jaccard = len(gt_genes.intersection(query_genes)) / len(gt_genes.union(query_genes))
    
    all_genes = ground_truth.index
    y_true = np.array([1 if gene in gt_genes else 0 for gene in all_genes])
    
    query_scores = -query.loc[all_genes, 'pvals_adj'].fillna(0)
    auprc = average_precision_score(y_true, query_scores)
    
    y_pred = (query.loc[all_genes, 'pvals_adj'] < 0.05).astype(int)
    f1 = f1_score(y_true, y_pred)
    
    return {
        f'jaccard_top_{n_top}': jaccard,
        f'f1_score_top_{n_top}': f1,
        'auprc': auprc
    }


def evaluate_deg_analysis(cfg):
    """Evaluate DEG downstream task"""
    print("\n" + "="*80)
    print("📊 [6/6] Performing Downstream DEG Analysis")
    print("="*80)
    
    N_TOP_GENES = 200
    
    # Load full high-quality data
    clean_expr_path = os.path.join(DATASET_DIR, 'raw', 'clean_expression.csv')
    cell_types_path = os.path.join(DATASET_DIR, 'raw', 'cell_type.tsv')
    
    full_expr_df = pd.read_csv(clean_expr_path, index_col=0)
    cell_types_s = pd.read_csv(cell_types_path, sep='\t', header=None, index_col=None).squeeze("columns")
    cell_types_s.index = full_expr_df.index
    
    # Automatically select the two most abundant cell types for DEG analysis
    cell_type_counts = cell_types_s.value_counts()
    if len(cell_type_counts) < 2:
        print("⚠️ Warning: Less than 2 cell types found. Skipping DEG analysis.")
        return None
    
    GROUP1 = cell_type_counts.index[0]
    GROUP2 = cell_type_counts.index[1]
    print(f"Auto-selected cell types for comparison: '{GROUP1}' (n={cell_type_counts[GROUP1]}) vs '{GROUP2}' (n={cell_type_counts[GROUP2]})")
    
    # Load HVGs
    hvg_genes = np.load(os.path.join(DATASET_DIR, 'processed', 'gene_names.npy'), allow_pickle=True)
    common_genes = [g for g in hvg_genes if g in full_expr_df.columns]
    full_expr_df = full_expr_df[common_genes]
    
    print(f"Filtered to {len(common_genes)} HVGs")
    
    # Simulate degradation
    print("Simulating degradation...")
    hq_data_full = full_expr_df.to_numpy().astype(np.float32)
    degraded_data_full = simulate_degradation(
        hq_data_full,
        three_prime_bias_strength=0.4,
        dropout_rate=0.25,
        noise_std=0.2
    )
    
    # Load cell type information
    ct_to_id_path = os.path.join(DATASET_DIR, 'processed', 'cell_type_to_id.npy')
    if os.path.exists(ct_to_id_path):
        ct_to_id = np.load(ct_to_id_path, allow_pickle=True).item()
        num_cell_types = len(ct_to_id)
    else:
        num_cell_types = 1
    
    # Load model and repair
    print("Repairing data with diffusion model...")
    
    ckpt_path = os.path.join(DATASET_DIR, 'checkpoints', 'best.pt')
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    stats = np.load(os.path.join(DATASET_DIR, 'processed', 'stats.npz'))
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    # Create model config and set num_cell_types
    model_cfg = ckpt.get('cfg', {}).get('model', {}).copy()
    model_cfg['num_cell_types'] = num_cell_types
    
    ddpm = DDPM(
        dim=ckpt['dim'], 
        device=DEVICE, 
        model_cfg=model_cfg,
        prediction_type=cfg['training'].get('prediction_type', 'x0')
    )
    ddpm.model.load_state_dict(ckpt['state_dict'])
    ddpm.model.eval()
    
    # Load cell type IDs
    cell_type_to_id = np.load(os.path.join(DATASET_DIR, 'processed', 'cell_type_to_id.npy'), allow_pickle=True).item()
    cell_type_ids_full = np.array([cell_type_to_id.get(ct, -1) for ct in cell_types_s])
    
    # Standardize and repair
    degraded_normalized_full = (degraded_data_full - gene_mean) / (gene_std + 1e-6)
    degraded_tensor_full = torch.from_numpy(degraded_normalized_full).float().to(DEVICE)
    cell_type_ids_tensor = torch.from_numpy(cell_type_ids_full).long().to(DEVICE)
    
    repaired_normalized_list = []
    with torch.no_grad():
        for i in tqdm(range(0, degraded_tensor_full.shape[0], 128), desc="Repairing"):
            batch_x = degraded_tensor_full[i:i+128]
            batch_ct = cell_type_ids_tensor[i:i+128]
            
            repaired_batch = ddpm.sample(
                shape=batch_x.shape,
                condition=batch_x,
                cell_type_id=batch_ct,
                use_ddim=True,
                ddim_steps=50,
                ddim_eta=0.0
            )
            repaired_normalized_list.append(repaired_batch.cpu().numpy())
    
    repaired_normalized_full = np.concatenate(repaired_normalized_list, axis=0)
    repaired_data_full = repaired_normalized_full * gene_std + gene_mean
    
    # Filter for target cell types and perform DEG
    print(f"\nPerforming DEG analysis on {GROUP1} vs {GROUP2}...")
    
    mask = cell_types_s.isin([GROUP1, GROUP2])
    cell_types_filtered = cell_types_s[mask]
    
    adata_hq = ad.AnnData(full_expr_df[mask])
    adata_hq.obs['cell_type'] = pd.Categorical(cell_types_filtered.values)
    
    adata_lq = ad.AnnData(pd.DataFrame(degraded_data_full, index=full_expr_df.index, columns=full_expr_df.columns)[mask])
    adata_lq.obs['cell_type'] = pd.Categorical(cell_types_filtered.values)
    
    adata_repaired = ad.AnnData(pd.DataFrame(repaired_data_full, index=full_expr_df.index, columns=full_expr_df.columns)[mask])
    adata_repaired.obs['cell_type'] = pd.Categorical(cell_types_filtered.values)
    
    deg_ground_truth = perform_deg(adata_hq, GROUP1, GROUP2)
    deg_low_quality = perform_deg(adata_lq, GROUP1, GROUP2)
    deg_repaired = perform_deg(adata_repaired, GROUP1, GROUP2)
    
    # Compare results
    results_lq = compare_deg_results(deg_ground_truth, deg_low_quality, N_TOP_GENES)
    results_repaired = compare_deg_results(deg_ground_truth, deg_repaired, N_TOP_GENES)
    
    final_report = {
        'low_quality_vs_ground_truth': results_lq,
        'repaired_vs_ground_truth': results_repaired,
    }
    
    # Save
    save_json(final_report, os.path.join(cfg['paths']['reports'], 'deg_analysis_report.json'))
    
    print("\n✅ DEG Analysis Complete")
    print(f"\nDegraded Data:")
    print(f"  Jaccard (Top {N_TOP_GENES}): {results_lq[f'jaccard_top_{N_TOP_GENES}']:.4f}")
    print(f"  AUPRC: {results_lq['auprc']:.4f}")
    print(f"\nRepaired Data (Ours):")
    print(f"  Jaccard (Top {N_TOP_GENES}): {results_repaired[f'jaccard_top_{N_TOP_GENES}']:.4f}")
    print(f"  AUPRC: {results_repaired['auprc']:.4f}")
    
    return final_report


# ============================================================================
# Main function
# ============================================================================

# ============================================================================
# Part 7: Generate Comprehensive Comparison Report (Comprehensive Comparison)
# ============================================================================

def generate_comprehensive_comparison(all_metrics, cfg):
    """Generate comprehensive comparison report"""
    print("\n" + "="*80)
    print("📊 [7/7] Generating Comprehensive Comparison Report")
    print("="*80)
    
    # Organize metrics for all models
    comparison = {}
    for model_name, metrics in all_metrics.items():
        if metrics is not None:
            comparison[model_name] = {
                'mse': metrics.get('mse', float('nan')),
                'pearson': metrics.get('pearson', float('nan')),
                'pr_auc': metrics.get('pr_auc_tpm1', float('nan')),
                'f1_tpm1': metrics.get('best_f1_tpm1', metrics.get('f1_tpm1', float('nan')))
            }
    
    # Save comprehensive comparison
    save_json(comparison, os.path.join(cfg['paths']['reports'], 'comprehensive_baseline_comparison.json'))
    
    # Print comparison table
    print("\n" + "="*80)
    print("📈 ALL MODELS COMPARISON")
    print("="*80)
    print(f"\n{'Model':<15} {'MSE':<12} {'Pearson':<12} {'PR-AUC':<12} {'F1 Score':<12}")
    print("-"*80)
    
    # Sort by Pearson correlation
    sorted_models = sorted(
        comparison.items(), 
        key=lambda x: x[1]['pearson'], 
        reverse=True
    )
    
    for model_name, metrics in sorted_models:
        marker = "⭐" if model_name == 'diffusion' else ""
        print(f"{model_name.upper():<15} {metrics['mse']:<12.4f} {metrics['pearson']:<12.4f} "
              f"{metrics['pr_auc']:<12.4f} {metrics['f1_tpm1']:<12.4f} {marker}")
    
    print("\n✅ Comprehensive Comparison Report Generated")
    return comparison


def main():
    """Run the full evaluation pipeline"""
    print("\n" + "="*80)
    print("🚀 FULL EVALUATION PIPELINE - ALL MODELS")
    print("="*80)
    print("\nThis script will evaluate:")
    print("  1. Diffusion Model (Ours)")
    print("  2. CQN Baseline")
    print("  3. DAE Baseline")
    print("  4. VAE Baseline")
    print("  5. MAGIC-like Baseline")
    print("  6. Downstream DEG Analysis")
    print("  7. Comprehensive Comparison")
    print()
    
    # Load configuration
    cfg = resolve_paths(
        load_config(os.path.join(DATASET_DIR, '..', '..', 'configs', 'config.yaml')),
        DATASET_DIR
    )
    
    # Execute all evaluation tasks
    all_metrics = {}
    
    try:
        # 1. Diffusion Model (main model)
        metrics_diffusion = evaluate_diffusion_model(cfg)
        if metrics_diffusion:
            all_metrics['diffusion'] = metrics_diffusion
        
        # 2. CQN Baseline
        metrics_cqn = evaluate_cqn_baseline(cfg)
        if metrics_cqn:
            all_metrics['cqn'] = metrics_cqn
        
        # 3. DAE Baseline
        metrics_dae = evaluate_dae_baseline(cfg)
        if metrics_dae:
            all_metrics['dae'] = metrics_dae
        
        # 4. VAE Baseline
        metrics_vae = evaluate_vae_baseline(cfg)
        if metrics_vae:
            all_metrics['vae'] = metrics_vae
        
        # 5. MAGIC-like Baseline
        metrics_magic = evaluate_magic_baseline(cfg)
        if metrics_magic:
            all_metrics['magic'] = metrics_magic
        
        # 6. DEG Analysis (only for Diffusion model)
        deg_report = evaluate_deg_analysis(cfg)
        
        # 7. Generate comprehensive comparison report
        comparison = generate_comprehensive_comparison(all_metrics, cfg)
        
        # Final summary
        print("\n" + "="*80)
        print("✅ ALL EVALUATIONS COMPLETE!")
        print("="*80)
        print("\n📁 Results saved to:")
        print(f"  - {os.path.join(cfg['paths']['reports'], 'metrics.json')} (Diffusion)")
        print(f"  - {os.path.join(cfg['paths']['reports'], 'cqn_metrics.json')}")
        print(f"  - {os.path.join(cfg['paths']['reports'], 'dae_metrics.json')}")
        print(f"  - {os.path.join(cfg['paths']['reports'], 'vae_metrics.json')}")
        print(f"  - {os.path.join(cfg['paths']['reports'], 'magic_metrics.json')}")
        print(f"  - {os.path.join(cfg['paths']['reports'], 'comprehensive_baseline_comparison.json')}")
        if deg_report is not None:
            print(f"  - {os.path.join(cfg['paths']['reports'], 'deg_analysis_report.json')}")
        print(f"  - {os.path.join(cfg['paths']['reports'], 'predictions.npz')}")
        print()
        print("🎯 Next steps:")
        print("  1. Run `python biological_evaluation.py` for biological metrics")
        print("  2. Run `python biological_evaluation_academic.py` for academic evaluation")
        print("  3. Run `python comprehensive_report.py` for detailed comparison")
        print()
        
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
