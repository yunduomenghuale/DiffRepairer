import os
import json
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from tqdm import tqdm

from common.config import load_config, resolve_paths
from common.utils import ensure_dir, seed_everything
from common.data import create_loader
from common.diffusion import DDPM

# Default dataset directory/config path (no parameters needed)
_DEFAULT_DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))


def main():
    dataset_dir = _DEFAULT_DATASET_DIR
    cfg = resolve_paths(load_config(os.path.abspath(os.path.join(dataset_dir, '..', '..', 'configs', 'config.yaml'))), dataset_dir)
    seed_everything(int(cfg.get('seed', 42)))

    paths = cfg['paths']
    ensure_dir(paths['checkpoints'])

    # --- Setup Logging ---
    log_path = os.path.join(paths['reports'], 'training_log.csv')
    log_data = []
    print(f"Training logs will be saved to {log_path}")
    # --- End Setup Logging ---

    train_npz = os.path.join(paths['processed'], 'train.npz')
    val_npz = os.path.join(paths['processed'], 'val.npz')

    tmp = np.load(train_npz)
    dim = tmp['x'].shape[1]

    train_loader = create_loader(train_npz, batch_size=int(cfg['training']['batch_size']), shuffle=True)
    val_loader = create_loader(val_npz, batch_size=int(cfg['training']['batch_size']), shuffle=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ddpm = DDPM(
        dim=dim,
        timesteps=int(cfg['training']['timesteps']),
        beta_start=float(cfg['training']['beta_start']),
        beta_end=float(cfg['training']['beta_end']),
        device=device,
        model_cfg=cfg.get('model')
    )

    optim_ = optim.Adam(ddpm.model.parameters(), lr=float(cfg['training']['lr']), weight_decay=float(cfg['training']['weight_decay']))

    best_val = float('inf')
    num_epochs = int(cfg['training']['epochs'])
    for epoch in range(1, num_epochs + 1):
        ddpm.model.train()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{num_epochs}')
        total = 0.0
        for x, y in pbar:
            x_cond = x.to(device)
            x0 = y.to(device)
            bsz = x0.size(0)
            t = torch.randint(0, ddpm.timesteps, (bsz,), device=device)
            bce_weight = float(cfg['training'].get('bce_weight', 0.0))
            rank_weight = float(cfg['training'].get('rank_weight', 0.0))
            loss = ddpm.p_losses(x0, t, cond=x_cond, bce_weight=bce_weight, rank_weight=rank_weight)
            optim_.zero_grad()
            loss.backward()
            optim_.step()
            total += loss.item() * bsz
            pbar.set_postfix(loss=loss.item())

        avg_train = total / len(train_loader.dataset)
        avg_val = 0.0

        ddpm.model.eval()
        with torch.no_grad():
            total_v = 0.0
            for x, y in val_loader:
                x_cond = x.to(device)
                x0 = y.to(device)
                bsz = x0.size(0)
                t = torch.randint(0, ddpm.timesteps, (bsz,), device=device)
                bce_weight = float(cfg['training'].get('bce_weight', 0.0))
                rank_weight = float(cfg['training'].get('rank_weight', 0.0))
                loss = ddpm.p_losses(x0, t, cond=x_cond, bce_weight=bce_weight, rank_weight=rank_weight)
                total_v += loss.item() * bsz
            avg_val = total_v / len(val_loader.dataset)

        ckpt = {
            'epoch': epoch,
            'state_dict': ddpm.model.state_dict(),
            'dim': dim,
            'cfg': cfg
        }
        torch.save(ckpt, os.path.join(paths['checkpoints'], 'last.pt'))
        if avg_val < best_val:
            best_val = avg_val
            torch.save(ckpt, os.path.join(paths['checkpoints'], 'best.pt'))

        log_entry = {'epoch': epoch, 'train_loss': avg_train, 'val_loss': avg_val}
        print(json.dumps(log_entry))
        log_data.append(log_entry)
        
        # Save logs every 10 epochs and at the end
        if epoch % 10 == 0 or epoch == num_epochs:
            df_log = pd.DataFrame(log_data)
            df_log.to_csv(log_path, index=False)


if __name__ == '__main__':
    main() 