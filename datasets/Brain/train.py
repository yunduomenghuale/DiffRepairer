"""
Score-based DAE: Single-step diffusion model with DEG Preservation
Adapted for Pancreas dataset
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from common.config import load_config, resolve_paths
from common.utils import ensure_dir, seed_everything
from common.data import create_loader_with_celltype
from common.diffusion import ConditionalLatentTransformer

_DEFAULT_DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))


class ScoreBasedDAE:
    """Score-based Denoising Autoencoder"""
    def __init__(self, model, device='cpu', score_weight=0.1):
        self.model = model
        self.device = device
        self.score_weight = score_weight
    
    def compute_loss(self, x_degraded, x_clean, cell_type_id=None):
        """Calculate loss: MSE + Score Matching"""
        t = torch.zeros(x_degraded.shape[0], device=self.device)
        x_pred = self.model(x=x_degraded, t=t, cond=x_degraded, cell_type_id=cell_type_id)
        
        # Main loss: MSE
        loss_mse = torch.mean((x_pred - x_clean) ** 2)
        
        # Auxiliary loss: Score Matching
        loss_score = 0.0
        if self.score_weight > 0:
            noise_level = 0.1
            noise = torch.randn_like(x_clean) * noise_level
            x_noisy = x_clean + noise
            x_denoised = self.model(x=x_noisy, t=t, cond=x_degraded, cell_type_id=cell_type_id)
            target_score = (x_clean - x_noisy) / (noise_level ** 2)
            pred_score = (x_denoised - x_noisy) / (noise_level ** 2)
            loss_score = torch.mean((pred_score - target_score) ** 2)
        
        # Total loss
        total_loss = loss_mse
        if self.score_weight > 0:
            total_loss += self.score_weight * loss_score
        
        return total_loss, loss_mse, loss_score


def main():
    dataset_dir = _DEFAULT_DATASET_DIR
    cfg = resolve_paths(load_config(os.path.abspath(os.path.join(dataset_dir, '..', '..', 'configs', 'config.yaml'))), dataset_dir)
    seed_everything(int(cfg.get('seed', 42)))

    paths = cfg['paths']
    ensure_dir(paths['checkpoints'])

    train_npz = os.path.join(paths['processed'], 'train.npz')
    val_npz = os.path.join(paths['processed'], 'val.npz')
    train_ct = os.path.join(paths['processed'], 'train_cell_type_ids.npy')
    val_ct = os.path.join(paths['processed'], 'val_cell_type_ids.npy')

    tmp = np.load(train_npz)
    dim = tmp['x'].shape[1]
    
    # Load cell type info
    ct_to_id_path = os.path.join(paths['processed'], 'cell_type_to_id.npy')
    if os.path.exists(ct_to_id_path):
        ct_to_id = np.load(ct_to_id_path, allow_pickle=True).item()
        num_cell_types = len(ct_to_id)
    else:
        num_cell_types = 1
    
    print(f"Data dimension: {dim}")
    print(f"Number of cell types: {num_cell_types}")
    print(f"Model: Score-based DAE (1-step diffusion) with DEG Preservation")

    train_loader = create_loader_with_celltype(train_npz, train_ct, batch_size=int(cfg['training']['batch_size']), shuffle=True)
    val_loader = create_loader_with_celltype(val_npz, val_ct, batch_size=int(cfg['training']['batch_size']), shuffle=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create model
    model_cfg = cfg.get('model', {}).copy()
    tkw = model_cfg.get('conditional_transformer', {})
    
    model = ConditionalLatentTransformer(
        dim=dim,
        num_tokens=int(tkw.get('num_tokens', 64)),
        num_cond_tokens=int(tkw.get('num_cond_tokens', 128)),
        embed_dim=int(tkw.get('embed_dim', 256)),
        num_layers=int(tkw.get('num_layers', 4)),
        num_heads=int(tkw.get('num_heads', 8)),
        time_dim=int(tkw.get('time_dim', 128)),
        dropout=float(tkw.get('dropout', 0.1)),
        num_cell_types=num_cell_types,
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Score-based DAE wrapper
    score_weight = float(cfg['training'].get('score_weight', 0.02))
    
    score_dae = ScoreBasedDAE(
        model, 
        device=device, 
        score_weight=score_weight
    )
    
    print(f"Loss weights: score={score_weight}")
    
    optimizer = optim.Adam(
        model.parameters(), 
        lr=float(cfg['training']['lr']), 
        weight_decay=float(cfg['training']['weight_decay'])
    )

    best_val = float('inf')
    num_epochs = int(cfg['training']['epochs'])
    
    # Early Stopping
    es_cfg = cfg['training'].get('early_stopping', {})
    patience = es_cfg.get('patience', 15)
    min_delta = es_cfg.get('min_delta', 1e-4)
    no_improve_count = 0
    best_epoch = 0
    
    history = {'epoch': [], 'train_loss': [], 'train_mse': [], 'train_score': [],
               'val_loss': [], 'val_mse': [], 'val_score': []}
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{num_epochs}')
        total_loss = 0.0
        total_mse = 0.0
        total_score = 0.0
        n_batches = 0
        
        for x, y, ct_id in pbar:
            x_degraded = x.to(device)
            x_clean = y.to(device)
            ct_id = ct_id.to(device)
            
            loss, loss_mse, loss_score = score_dae.compute_loss(x_degraded, x_clean, ct_id)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_mse += loss_mse.item()
            if isinstance(loss_score, torch.Tensor):
                total_score += loss_score.item()
            else:
                total_score += loss_score if loss_score else 0.0
            n_batches += 1
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'mse': f"{loss_mse.item():.4f}"})

        avg_train = total_loss / n_batches
        avg_train_mse = total_mse / n_batches
        avg_train_score = total_score / n_batches

        # Validation
        model.eval()
        with torch.no_grad():
            total_v = 0.0
            total_v_mse = 0.0
            total_v_score = 0.0
            n_val_batches = 0
            
            for x, y, ct_id in val_loader:
                x_degraded = x.to(device)
                x_clean = y.to(device)
                ct_id = ct_id.to(device)
                
                loss, loss_mse, loss_score = score_dae.compute_loss(x_degraded, x_clean, ct_id)
                
                total_v += loss.item()
                total_v_mse += loss_mse.item()
                if isinstance(loss_score, torch.Tensor):
                    total_v_score += loss_score.item()
                else:
                    total_v_score += loss_score if loss_score else 0.0
                n_val_batches += 1
            
            avg_val = total_v / n_val_batches
            avg_val_mse = total_v_mse / n_val_batches
            avg_val_score = total_v_score / n_val_batches

        # Save history
        history['epoch'].append(epoch)
        history['train_loss'].append(avg_train)
        history['train_mse'].append(avg_train_mse)
        history['train_score'].append(avg_train_score)
        history['val_loss'].append(avg_val)
        history['val_mse'].append(avg_val_mse)
        history['val_score'].append(avg_val_score)
        
        ckpt = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'dim': dim,
            'num_cell_types': num_cell_types,
            'cfg': cfg
        }
        torch.save(ckpt, os.path.join(paths['checkpoints'], 'last.pt'))
        
        # Check for improvement
        if avg_val < best_val - min_delta:
            best_val = avg_val
            best_epoch = epoch
            no_improve_count = 0
            torch.save(ckpt, os.path.join(paths['checkpoints'], 'best.pt'))
            status = '✓ improved'
        else:
            no_improve_count += 1
            status = f'no improve ({no_improve_count}/{patience})'
        
        log_dict = {
            'epoch': epoch, 
            'train_loss': avg_train, 
            'train_mse': avg_train_mse,
            'val_loss': avg_val,
            'val_mse': avg_val_mse,
            'status': status
        }
        print(json.dumps(log_dict))
        
        # Early stopping check
        if no_improve_count >= patience:
            print(f"\n🛑 Early stopping triggered after {epoch} epochs (best: epoch {best_epoch}, val_loss={best_val:.6f})")
            break
    
    # Save history
    history_json_path = os.path.join(paths['reports'], 'history.json')
    ensure_dir(paths['reports'])
    with open(history_json_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\n✅ Training history saved to {history_json_path}")
    
    history_df = pd.DataFrame(history)
    history_csv_path = os.path.join(paths['reports'], 'training_log.csv')
    history_df.to_csv(history_csv_path, index=False)
    print(f"✅ Training log saved to {history_csv_path}")
    
    # Plot training curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].plot(history['epoch'], history['train_loss'], 'o-', label='Train Loss')
    axes[0].plot(history['epoch'], history['val_loss'], 's-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['epoch'], history['train_mse'], 'o-', label='Train MSE')
    axes[1].plot(history['epoch'], history['val_mse'], 's-', label='Val MSE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MSE')
    axes[1].set_title('Training MSE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    curve_path = os.path.join(paths['reports'], 'training_curve.png')
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    print(f"✅ Training curve saved to {curve_path}")
    plt.close()


if __name__ == '__main__':
    main()
