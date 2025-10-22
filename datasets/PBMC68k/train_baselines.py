"""
Train baseline models for comparison:
1. Simple Denoising Autoencoder (DAE)
2. Variational Autoencoder (VAE)
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

from common.config import load_config, resolve_paths
from common.data import ExpressionPairWithCellTypeDataset, create_loader_with_celltype


class DenoisingAutoencoder(nn.Module):
    """Simple Denoising Autoencoder"""
    def __init__(self, input_dim, hidden_dims=[512, 256, 128]):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([


                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        for hidden_dim in reversed(hidden_dims[:-1]):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon


class VAE(nn.Module):
    """Variational Autoencoder"""
    def __init__(self, input_dim, latent_dim=128, hidden_dims=[512, 256]):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        self.encoder = nn.Sequential(*encoder_layers)
        
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar


def train_dae(model, train_loader, val_loader, device, epochs=50, lr=1e-3, save_path=None):
    """Train Denoising Autoencoder"""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for x, y, _ in tqdm(train_loader, desc=f"DAE Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            y_pred = model(x)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                y_pred = model(x)
                loss = criterion(y_pred, y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss
                }, save_path)
    
    return history


def train_vae(model, train_loader, val_loader, device, epochs=50, lr=1e-3, beta=0.001, save_path=None):
    """Train VAE with beta-VAE loss"""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for x, y, _ in tqdm(train_loader, desc=f"VAE Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            y_pred, mu, logvar = model(x)
            
            # Clamp logvar to prevent numerical instability
            logvar = torch.clamp(logvar, min=-10, max=10)
            
            # VAE loss: reconstruction + KL divergence
            recon_loss = nn.functional.mse_loss(y_pred, y, reduction='sum') / x.size(0)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
            loss = recon_loss + beta * kl_loss
            
            # Check for NaN/Inf
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  Warning: NaN/Inf loss detected, skipping batch")
                continue
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                y_pred, mu, logvar = model(x)
                
                # Clamp logvar
                logvar = torch.clamp(logvar, min=-10, max=10)
                
                recon_loss = nn.functional.mse_loss(y_pred, y, reduction='sum') / x.size(0)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
                loss = recon_loss + beta * kl_loss
                
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'val_loss': val_loss
                }, save_path)
    
    return history


def main():
    dataset_dir = os.path.abspath(os.path.dirname(__file__))
    cfg = resolve_paths(load_config(os.path.join(dataset_dir, '..', '..', 'configs', 'config.yaml')), dataset_dir)
    paths = cfg['paths']
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load data
    train_loader = create_loader_with_celltype(
        os.path.join(paths['processed'], 'train.npz'),
        os.path.join(paths['processed'], 'train_cell_type_ids.npy'),
        batch_size=32,
        shuffle=True
    )
    val_loader = create_loader_with_celltype(
        os.path.join(paths['processed'], 'val.npz'),
        os.path.join(paths['processed'], 'val_cell_type_ids.npy'),
        batch_size=32,
        shuffle=False
    )
    
    # Get input dimension from first batch
    sample_x, _, _ = next(iter(train_loader))
    input_dim = sample_x.shape[1]
    
    print(f"\n{'='*60}")
    print("Training Baseline Models")
    print(f"{'='*60}\n")
    
    # Train DAE
    print("\n[1/2] Training Denoising Autoencoder...")
    dae = DenoisingAutoencoder(input_dim=input_dim, hidden_dims=[512, 256, 128])
    dae_save_path = os.path.join(paths['checkpoints'], 'dae_best.pt')
    dae_history = train_dae(dae, train_loader, val_loader, device, epochs=120, lr=1e-3, save_path=dae_save_path)
    
    with open(os.path.join(paths['reports'], 'dae_history.json'), 'w') as f:
        json.dump(dae_history, f, indent=2)
    print(f"✅ DAE training complete. Best val_loss: {min(dae_history['val_loss']):.4f}")
    
    # Train VAE
    print("\n[2/2] Training Variational Autoencoder...")
    vae = VAE(input_dim=input_dim, latent_dim=128, hidden_dims=[512, 256])
    vae_save_path = os.path.join(paths['checkpoints'], 'vae_best.pt')
    # Lower learning rate and beta to prevent numerical instability
    vae_history = train_vae(vae, train_loader, val_loader, device, epochs=120, lr=5e-4, beta=0.0001, save_path=vae_save_path)
    
    with open(os.path.join(paths['reports'], 'vae_history.json'), 'w') as f:
        json.dump(vae_history, f, indent=2)
    print(f"✅ VAE training complete. Best val_loss: {min(vae_history['val_loss']):.4f}")
    
    print(f"\n{'='*60}")
    print("✅ All baseline models trained successfully!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
