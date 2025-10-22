import os
import numpy as np
import torch

from common.config import load_config, resolve_paths
from common.data import ExpressionPairDataset
from common.metrics import compute_metrics
from common.utils import save_json
from common.diffusion import DDPM

_DEFAULT_DATASET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))


def main():
    dataset_dir = _DEFAULT_DATASET_DIR
    cfg = resolve_paths(load_config(os.path.abspath(os.path.join(dataset_dir, '..', '..', 'configs', 'config.yaml'))), dataset_dir)
    paths = cfg['paths']

    test_npz = os.path.join(paths['processed'], 'test.npz')
    ds = ExpressionPairDataset(test_npz)

    ckpt_path = os.path.join(paths['checkpoints'], 'best.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(paths['checkpoints'], 'last.pt')
    ckpt = torch.load(ckpt_path, map_location='cpu')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ddpm = DDPM(dim=int(ckpt['dim']), timesteps=int(cfg['training']['timesteps']), device=device,
                beta_start=float(cfg['training']['beta_start']), beta_end=float(cfg['training']['beta_end']), hidden=int(cfg['training']['hidden']))
    ddpm.model.load_state_dict(ckpt['state_dict'])
    ddpm.model.eval()

    x_deg = torch.from_numpy(ds.x).to(device)
    with torch.no_grad():
        batch = 128
        preds = []
        for i in range(0, x_deg.shape[0], batch):
            cond = x_deg[i:i+batch]
            y_hat = ddpm.sample(shape=cond.shape, condition=cond, guidance_scale=0.5)
            preds.append(y_hat.cpu().numpy())
        y_pred = np.concatenate(preds, axis=0)

    metrics = compute_metrics(ds.y, y_pred)
    save_json(metrics, os.path.join(paths['reports'], 'metrics.json'))
    print(metrics)


if __name__ == '__main__':
    main() 