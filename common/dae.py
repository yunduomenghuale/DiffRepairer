import torch
import torch.nn as nn
import numpy as np
import os
import json
import sys
import importlib.util
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader

# --- Dynamic import of pack_all ---
def _import_pack_all(dataset_dir: str):
    """Dynamically imports the pack_all function from the compare.py within a given dataset directory."""
    compare_py_path = os.path.join(dataset_dir, 'compare.py')
    if not os.path.exists(compare_py_path):
        raise FileNotFoundError(f"compare.py not found in {dataset_dir}")

    spec = importlib.util.spec_from_file_location("compare", compare_py_path)
    compare_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_module)
    return compare_module.pack_all

class DenoisingAutoencoder(nn.Module):
    """Upgraded MLP-based Denoising Autoencoder with LayerNorm and Dropout."""
    def __init__(self, dim: int, hidden: int = 1024, bottleneck: int = 256, dropout: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.LayerNorm(hidden // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden // 2),
            nn.SiLU(),
            nn.LayerNorm(hidden // 2),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_and_evaluate_dae(
    dataset_dir: str,
    device: str = 'cpu',
    hidden_dim: int = 1024,
    bottleneck_dim: int = 256,
    epochs: int = 200,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
):
    """
    Main function to train and evaluate the Denoising Autoencoder.
    """
    processed_dir = os.path.join(dataset_dir, 'processed')
    reports_dir = os.path.join(dataset_dir, 'reports')
    os.makedirs(reports_dir, exist_ok=True)

    # Load data
    print("DAE Benchmark: Loading data...")
    train_data = np.load(os.path.join(processed_dir, 'train.npz'))
    test_data = np.load(os.path.join(processed_dir, 'test.npz'))
    
    X_train, Y_train = torch.from_numpy(train_data['x']).float(), torch.from_numpy(train_data['y']).float()
    X_test, Y_test = torch.from_numpy(test_data['x']).float(), torch.from_numpy(test_data['y']).float()
    
    train_dataset = TensorDataset(X_train, Y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model setup
    num_genes = X_train.shape[1]
    model = DenoisingAutoencoder(dim=num_genes, hidden=hidden_dim, bottleneck=bottleneck_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    print(f"DAE Benchmark: Starting training for {epochs} epochs on device '{device}'...")
    pbar_train = tqdm(range(epochs), desc="Training DAE")
    for epoch in pbar_train:
        model.train()
        total_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            y_pred = model(x_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        pbar_train.set_postfix(loss=f"{avg_loss:.4f}")

    # Evaluation
    print("DAE Benchmark: Evaluating model on test set...")
    model.eval()
    
    Y_pred_list = []
    with torch.no_grad():
        # Using DataLoader for batching during evaluation
        test_dataset = TensorDataset(X_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size * 2) # Larger batch size for eval
        pbar_eval = tqdm(test_loader, desc="Evaluating DAE")

        for (x_batch,) in pbar_eval:
            x_batch = x_batch.to(device)
            y_pred_batch = model(x_batch)
            Y_pred_list.append(y_pred_batch.cpu())

        Y_pred = torch.cat(Y_pred_list, dim=0).numpy()
        
    print("Prediction complete. Now calculating metrics...")
    
    # Un-normalize data for metric calculation
    stats = np.load(os.path.join(processed_dir, 'stats.npz'))
    gene_mean = stats['gene_mean']
    gene_std = stats['gene_std']
    
    # Calculate comprehensive metrics using the dynamically imported pack_all
    pack_all = _import_pack_all(dataset_dir)
    metrics = pack_all(Y_test.numpy(), Y_pred, gene_mean, gene_std)
    
    print("DAE Benchmark: Metrics calculated.")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  - {k}: {v:.4f}")

    # Save results
    results_path = os.path.join(reports_dir, 'dae.json')
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"DAE Benchmark: Saved metrics to {results_path}")

    return metrics 