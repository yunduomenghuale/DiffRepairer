from typing import Tuple, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        device = t.device
        half = self.embed_dim // 2
        freqs = torch.exp(
            torch.linspace(math.log(1.0), math.log(10000.0), steps=half, device=device)
        )
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.embed_dim:
            emb = torch.nn.functional.pad(emb, (0, self.embed_dim - emb.shape[-1]))
        return emb


class MLPDenoiser(nn.Module):
    """Simple MLP-based denoiser with time and condition embedding."""
    def __init__(self, dim: int, hidden: int = 512, time_dim: int = 128):
        super().__init__()
        self.time_mlp = SinusoidalTimeEmbedding(time_dim)
        self.time_proj = nn.Linear(time_dim, hidden)
        
        # Input projection: concatenate noisy data and condition
        self.in_proj = nn.Linear(dim * 2, hidden)
        
        # MLP backbone
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        
        # Output projection
        self.out_proj = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, D) - Noisy data
        # t: (B,) - Timestep
        # cond: (B, D) - Conditional data (degraded expression)
        t_emb = self.time_mlp(t)
        t_emb = self.time_proj(t_emb)
        
        # Concatenate input and condition
        x_cond = torch.cat([x, cond], dim=-1)
        h = self.in_proj(x_cond)
        
        # Add time embedding
        h = h + t_emb
        
        # Process through MLP
        h = self.net(h)
        
        # Output
        return self.out_proj(h)


class LatentTransformerDenoiser(nn.Module):
    """
    Simplified Latent Transformer for unconditional denoising.
    Uses learned latent tokens processed by standard Transformer encoder.
    """
    def __init__(
        self,
        dim: int,
        num_tokens: int = 64,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        time_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.time_mlp = SinusoidalTimeEmbedding(time_dim)

        # Projection layers
        self.in_proj = nn.Linear(dim, embed_dim)
        self.time_proj = nn.Linear(time_dim, embed_dim)

        # Learnable latent tokens
        self.latents = nn.Parameter(torch.randn(num_tokens, embed_dim) * 0.02)

        # Standard Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.out_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, dim)
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x: (B, D) - Noisy data
        # t: (B,) - Timestep
        B = x.shape[0]

        # Project inputs
        x_emb = self.in_proj(x)
        t_emb = self.time_mlp(t)
        t_emb = self.time_proj(t_emb)

        # Prepare latents with time and input information
        h = self.latents.unsqueeze(0).expand(B, -1, -1) + t_emb.unsqueeze(1) + x_emb.unsqueeze(1)

        # Process through Transformer encoder
        h = self.encoder(h)

        # Pool and project to output
        h_pool = h.mean(dim=1)
        out = self.out_proj(h_pool)
        return out


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.in_proj = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.out_proj = nn.Sequential(
            nn.GroupNorm(1, out_channels),
            nn.SiLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        )

    def forward(self, x, t):
        x = self.in_proj(x)
        t_emb = self.time_proj(t.squeeze(-1)).unsqueeze(-1)
        x = x + t_emb
        return self.out_proj(x)


class ConditionalUNet(nn.Module):
    """
    1D U-Net model for gene expression data with conditioning.
    """
    def __init__(self, dim, time_dim=128, num_cell_types=10, embed_dim=256):
        super().__init__()
        self.time_mlp = SinusoidalTimeEmbedding(time_dim)
        self.cell_type_embedding = nn.Embedding(num_cell_types, time_dim)

        self.down_blocks = nn.ModuleList([
            ResBlock(2, 64, time_dim),  # Input is x + cond
            ResBlock(64, 128, time_dim),
            ResBlock(128, embed_dim, time_dim)
        ])
        
        self.mid_block = ResBlock(embed_dim, embed_dim, time_dim)
        
        self.up_blocks = nn.ModuleList([
            ResBlock(embed_dim + 128, 128, time_dim),
            ResBlock(128 + 64, 64, time_dim),
            ResBlock(64, 1, time_dim) # Final block
        ])

    def forward(self, x, t, cond, cell_type_id):
        # Reshape to (B, C, L) and concatenate condition
        x = x.unsqueeze(1)
        cond = cond.unsqueeze(1)
        h = torch.cat([x, cond], dim=1)
        
        # Time and cell type embeddings
        t_emb = self.time_mlp(t)
        if cell_type_id is not None:
            # Ensure cell_type_id is long type
            ct_emb = self.cell_type_embedding(cell_type_id.long())
            t_emb = t_emb + ct_emb
        t_emb = t_emb.unsqueeze(-1)

        residuals = []
        # Down path
        for i, block in enumerate(self.down_blocks):
            h = block(h, t_emb)
            if i < len(self.down_blocks) - 1:
                residuals.append(h)
                h = F.avg_pool1d(h, kernel_size=2)

        # Middle block
        h = self.mid_block(h, t_emb)
        
        # Up path
        for block in self.up_blocks:
            if residuals:
                res = residuals.pop()
                h = F.interpolate(h, size=res.shape[-1], mode='linear')
                h = torch.cat([h, res], dim=1)
            
            h = block(h, t_emb)
        
        # Final output size check
        if h.shape[-1] != x.shape[-1]:
            h = F.interpolate(h, size=x.shape[-1], mode='linear')

        return h.squeeze(1)


class ConditionalLatentTransformer(nn.Module):
    """
    Enhanced conditional Transformer denoiser model
    Uses multi-level condition injection: concatenation + multi-token cross-attention + FiLM modulation + cell type embedding
    """
    def __init__(
        self,
        dim: int,
        num_tokens: int = 64,
        num_cond_tokens: int = 128,  # Split condition into multiple tokens to avoid information bottleneck
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        time_dim: int = 128,
        dropout: float = 0.1,
        num_cell_types: int = 10,  # Number of cell types (default 10, supports multiple datasets)
    ):
        super().__init__()
        self.dim = dim
        self.num_cond_tokens = num_cond_tokens
        self.num_cell_types = num_cell_types
        
        self.time_mlp = SinusoidalTimeEmbedding(time_dim)
        
        # Input projection (including concatenated condition)
        self.in_proj = nn.Linear(dim * 2, embed_dim)
        self.time_proj = nn.Linear(time_dim, embed_dim)
        
        # Cell type embedding
        self.cell_type_embedding = nn.Embedding(
            num_embeddings=num_cell_types,
            embedding_dim=embed_dim
        )
        
        # Condition projection to multiple tokens - with more conservative initialization
        self.cond_token_proj = nn.Sequential(
            nn.Linear(dim, embed_dim * num_cond_tokens),
            nn.LayerNorm(embed_dim * num_cond_tokens),
        )
        # Small initialization to avoid gradient explosion
        nn.init.xavier_uniform_(self.cond_token_proj[0].weight, gain=0.01)
        nn.init.zeros_(self.cond_token_proj[0].bias)
        
        # FiLM generator - zero-initialize the last layer so that FiLM is initially inactive
        self.film_gen = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim * 2 * num_layers)
        )
        # Zero-initialize the last layer to make the initial FiLM an identity transformation
        nn.init.zeros_(self.film_gen[2].weight)
        nn.init.zeros_(self.film_gen[2].bias)
        
        # Learnable latent tokens
        self.latents = nn.Parameter(torch.randn(num_tokens, embed_dim) * 0.02)
        
        # Transformer blocks with cross-attention
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(nn.ModuleDict({
                'norm1': nn.LayerNorm(embed_dim),
                'self_attn': nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout),
                'norm2': nn.LayerNorm(embed_dim),
                'cross_attn': nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout),
                'norm3': nn.LayerNorm(embed_dim),
                'ffn': nn.Sequential(
                    nn.Linear(embed_dim, embed_dim * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(embed_dim * 4, embed_dim),
                    nn.Dropout(dropout)
                ),
            }))
        
        # Output projection
        self.out_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, dim)
        )
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, cell_type_id: torch.Tensor = None) -> torch.Tensor:
        """
        x: (B, D) - Noisy data
        t: (B,) - Timestep
        cond: (B, D) - Condition (low-quality data)
        cell_type_id: (B,) - Cell type ID (optional)
        """
        B = x.shape[0]
        
        # 1. Concatenate condition (first injection method)
        x_concat = torch.cat([x, cond], dim=-1)  # (B, 2*D)
        x_emb = self.in_proj(x_concat)  # (B, embed_dim)
        
        # 2. Time embedding
        t_emb = self.time_mlp(t)
        t_emb = self.time_proj(t_emb)
        
        # 3. Cell type embedding (if provided)
        if cell_type_id is not None:
            # Filter out -1 (which indicates no cell type information)
            valid_mask = (cell_type_id >= 0) & (cell_type_id < self.num_cell_types)
            ct_emb = torch.zeros(B, self.in_proj.out_features, device=x.device)
            if valid_mask.any():
                valid_ids = cell_type_id[valid_mask]
                ct_emb[valid_mask] = self.cell_type_embedding(valid_ids)
        else:
            ct_emb = torch.zeros(B, self.in_proj.out_features, device=x.device)
        
        # 3. Convert condition to multiple tokens (second injection method)
        cond_flat = self.cond_token_proj(cond)  # (B, embed_dim * num_cond_tokens)
        cond_tokens = cond_flat.view(B, self.num_cond_tokens, -1)  # (B, num_cond_tokens, embed_dim)
        
        # 4. Generate FiLM parameters (third injection method)
        film_params = self.film_gen(x_emb)  # (B, embed_dim * 2 * num_layers)
        film_params = film_params.view(B, len(self.blocks), 2, -1)  # (B, num_layers, 2, embed_dim)
        
        # 5. Initialize latents, fusing all embeddings
        h = self.latents.unsqueeze(0).expand(B, -1, -1)  # (B, num_tokens, embed_dim)
        h = h + t_emb.unsqueeze(1) + x_emb.unsqueeze(1) + ct_emb.unsqueeze(1)
        
        # 6. Transformer processing
        for layer_idx, block in enumerate(self.blocks):
            # Self-attention
            res = h
            h = block['norm1'](h)
            h_attn, _ = block['self_attn'](h, h, h)
            h = h_attn + res
            
            # Cross-attention to multiple condition tokens
            res = h
            h = block['norm2'](h)
            h_cross, _ = block['cross_attn'](h, cond_tokens, cond_tokens)
            h = h_cross + res
            
            # FiLM modulation - use tanh to limit the scale range
            scale = torch.tanh(film_params[:, layer_idx, 0, :]).unsqueeze(1) * 0.1  # (B, 1, embed_dim)
            shift = film_params[:, layer_idx, 1, :].unsqueeze(1) * 0.1  # (B, 1, embed_dim)
            h = h * (1 + scale) + shift
            
            # Feed-forward
            res = h
            h = block['norm3'](h)
            h = block['ffn'](h) + res
            
            # Numerical stability check
            if torch.isnan(h).any() or torch.isinf(h).any():
                print(f"Warning: NaN/Inf detected in layer {layer_idx}")
                h = torch.nan_to_num(h, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 7. Output
        h_pool = h.mean(dim=1)
        out = self.out_proj(h_pool)
        return out


class DDPM:
    """Minimal DDPM utilities for training/sampling in vector space.
    beta schedule: linear or cosine.
    Supports MLP or Transformer backbones.
    """
    @staticmethod
    def _cosine_beta_schedule(timesteps: int, device: str, s: float = 0.008):
        """
        Cosine beta schedule from https://arxiv.org/abs/2102.09672
        Friendlier to sparse data, with gentler noising in the early stages
        """
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, device=device) / timesteps
        alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def __init__(
        self,
        dim: int,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = 'cpu',
        model_cfg: Optional[dict] = None,
        prediction_type: str = 'epsilon',  # 'epsilon' or 'x0'
        beta_schedule: str = 'linear',  # 'linear' or 'cosine'
    ):
        self.device = device
        self.dim = dim
        self.timesteps = timesteps
        self.prediction_type = prediction_type  # Added: choose to predict noise or x0
        
        # 🔥 Beta schedule selection
        if beta_schedule == 'cosine':
            # Cosine schedule (better for sparse data)
            self.betas = self._cosine_beta_schedule(timesteps, device)
        else:
            # Linear schedule (default)
            self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1, device=device), self.alphas_cumprod[:-1]], dim=0)
        
        cfg = model_cfg or {}
        model_type = cfg.get('type', 'transformer') # Default to transformer
        
        if model_type == 'conditional_transformer':
            # New conditional Transformer
            tkw = cfg.get('conditional_transformer', {})
            # Prioritize num_cell_types from top-level cfg, then from sub-config, finally use default
            num_cell_types = int(cfg.get('num_cell_types', tkw.get('num_cell_types', 10)))
            self.model = ConditionalLatentTransformer(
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
            self.is_conditional = True
        elif model_type == 'conditional_unet':
            ukw = cfg.get('conditional_unet', {})
            num_cell_types = int(cfg.get('num_cell_types', ukw.get('num_cell_types', 10)))
            self.model = ConditionalUNet(
                dim=dim,
                time_dim=int(ukw.get('time_dim', 128)),
                num_cell_types=num_cell_types,
                embed_dim=int(ukw.get('embed_dim', 256))
            ).to(device)
            self.is_conditional = True
        elif model_type == 'transformer':
            tkw = cfg.get('transformer', {})
            self.model = LatentTransformerDenoiser(
                dim=dim,
                num_tokens=int(tkw.get('num_tokens', 64)),
                embed_dim=int(tkw.get('embed_dim', 256)),
                num_layers=int(tkw.get('num_layers', 4)),
                num_heads=int(tkw.get('num_heads', 8)),
                time_dim=int(tkw.get('time_dim', 128)),
                dropout=float(tkw.get('dropout', 0.1)),
            ).to(device)
            self.is_conditional = False
        else: # mlp (deprecated)
            mkw = cfg.get('mlp', {})
            self.model = MLPDenoiser(
                dim=dim,
                hidden=int(mkw.get('hidden', 512)),
                time_dim=int(mkw.get('time_dim', 128))
            ).to(device)
            self.is_conditional = False

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        # x_t = sqrt(a_bar_t)*x0 + sqrt(1-a_bar_t)*noise
        a_bar = self.alphas_cumprod[t]
        while a_bar.dim() < x0.dim():
            a_bar = a_bar.unsqueeze(-1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise

    def _predict_x0_from_eps(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a_bar = self.alphas_cumprod[t]
        while a_bar.dim() < x_t.dim():
            a_bar = a_bar.unsqueeze(-1)
        return (x_t - torch.sqrt(1.0 - a_bar) * eps) / torch.sqrt(a_bar)

    def p_losses(self, x0: torch.Tensor, t: torch.Tensor, cond: torch.Tensor = None, cell_type_id: torch.Tensor = None, bce_weight: float = 0.0, rank_weight: float = 0.0, sparse_weight: float = 0.0, zero_weight: float = 0.1) -> torch.Tensor:
        """
        Calculate training loss (conditional diffusion version)
        
        Args:
            x0: (B, D) high-quality data (training target)
            t: (B,) timesteps
            cond: (B, D) degraded data (condition, used to guide denoising)
            cell_type_id: (B,) cell type IDs
            bce_weight: BCE loss weight
            rank_weight: Ranking loss weight
            sparse_weight: Weighted MSE for sparse data (0 means not used)
            zero_weight: Weight for zero positions (used when sparse_weight > 0, non-zero positions have weight 1.0)
        """
        # Sample noise on high-quality data x0
        noise = torch.randn_like(x0)
        
        # Forward diffusion: add noise to x0 to get x_t
        x_t = self.q_sample(x0, t, noise)
        
        # Calculate normalized timesteps (avoid division by zero)
        t_float = (t.float() + 1e-8) / float(max(self.timesteps - 1, 1))
        
        # Model prediction, using cond (degraded data) as condition
        if self.is_conditional:
            if cond is None:
                raise ValueError("Conditional model requires cond parameter!")
            # Fix: ensure all conditional parameters are passed by keyword
            model_output = self.model(x=x_t, t=t_float, cond=cond, cell_type_id=cell_type_id)
        else:
            model_output = self.model(x=x_t, t=t_float)
        
        # Calculate loss based on prediction_type
        if self.prediction_type == 'x0':
            # x0-prediction: directly predict clean data
            squared_error = (model_output - x0) ** 2
            
            # 🔧 Sparse data optimization: weighted MSE
            if sparse_weight > 0:
                # Non-zero positions have weight 1.0, zero positions have weight zero_weight
                weights = torch.where(x0 > 0, torch.ones_like(x0), torch.full_like(x0, zero_weight))
                loss_mse = torch.mean(squared_error * weights)
            else:
                loss_mse = torch.mean(squared_error)
            
            x0_pred = model_output
        else:  # epsilon-prediction
            # ε-prediction: predict noise
            squared_error = (model_output - noise) ** 2
            
            # 🔧 Sparse data optimization: weighted MSE based on x0
            if sparse_weight > 0:
                weights = torch.where(x0 > 0, torch.ones_like(x0), torch.full_like(x0, zero_weight))
                loss_mse = torch.mean(squared_error * weights)
            else:
                loss_mse = torch.mean(squared_error)
            
            x0_pred = self._predict_x0_from_eps(x_t, t, model_output)
        
        total_loss = loss_mse

        if bce_weight > 0 or rank_weight > 0:
            if bce_weight > 0:
                labels = (x0 > 0).float()
                loss_bce = torch.nn.functional.binary_cross_entropy_with_logits(x0_pred, labels)
                total_loss = total_loss + bce_weight * loss_bce

            if rank_weight > 0:
                bsz, dim = x0.shape
                x0_flat = x0.view(bsz * dim)
                x0_pred_flat = x0_pred.view(bsz * dim)
                num_pairs = bsz * 10
                idx1 = torch.randint(0, bsz * dim, (num_pairs,), device=x0.device)
                idx2 = torch.randint(0, bsz * dim, (num_pairs,), device=x0.device)
                mask = (x0_flat[idx1] != x0_flat[idx2])
                idx1, idx2 = idx1[mask], idx2[mask]
                y1, y2 = x0_flat[idx1], x0_flat[idx2]
                pred1, pred2 = x0_pred_flat[idx1], x0_pred_flat[idx2]
                mask1 = y1 > y2
                mask2 = y2 > y1
                pred_higher = torch.cat([pred1[mask1], pred2[mask2]], dim=0)
                pred_lower = torch.cat([pred2[mask1], pred1[mask2]], dim=0)
                if pred_higher.shape[0] > 0:
                    margin = 0.1
                    loss_rank = torch.mean(torch.clamp(margin - (pred_higher - pred_lower), min=0))
                    total_loss = total_loss + rank_weight * loss_rank
        
        return total_loss

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: int, cond: torch.Tensor = None, cell_type_id: torch.Tensor = None) -> torch.Tensor:
        beta_t = self.betas[t]
        alpha_t = self.alphas[t]
        a_bar_t = self.alphas_cumprod[t]
        t_float = torch.full((x_t.shape[0],), float(t) / float(max(self.timesteps - 1, 1)), device=x_t.device)
        
        # Pass condition depending on model type
        if self.is_conditional:
            if cond is None:
                raise ValueError("Conditional model requires cond parameter")
            model_output = self.model(x_t, t_float, cond, cell_type_id)
        else:
            model_output = self.model(x_t, t_float)
        
        # Interpret model output based on prediction_type
        if self.prediction_type == 'x0':
            x0_pred = model_output
            eps = (x_t - torch.sqrt(a_bar_t) * x0_pred) / torch.sqrt(1 - a_bar_t)
        else:  # epsilon
            eps = model_output
            
        mean = (1.0 / torch.sqrt(alpha_t)) * (x_t - (beta_t / torch.sqrt(1 - a_bar_t)) * eps)
        if t > 0:
            noise = torch.randn_like(x_t)
        else:
            noise = torch.zeros_like(x_t)
        return mean + torch.sqrt(self.betas[t]) * noise

    @torch.no_grad()
    def ddim_sample_step(self, x_t: torch.Tensor, t: int, t_prev: int, cond: torch.Tensor = None, cell_type_id: torch.Tensor = None, eta: float = 0.0) -> torch.Tensor:
        """
        DDIM sampling step. When eta=0, it's fully deterministic.
        When eta=1, it recovers DDPM sampling.
        """
        t_float = torch.full((x_t.shape[0],), float(t) / float(max(self.timesteps - 1, 1)), device=x_t.device)
        
        # Pass condition depending on model type
        if self.is_conditional:
            if cond is None:
                raise ValueError("Conditional model requires cond parameter")
            model_output = self.model(x_t, t_float, cond, cell_type_id)
        else:
            model_output = self.model(x_t, t_float)
        
        a_bar_t = self.alphas_cumprod[t]
        a_bar_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.ones_like(a_bar_t)
        
        # Interpret model output and predict x0 based on prediction_type
        if self.prediction_type == 'x0':
            x0_pred = model_output
            eps = (x_t - torch.sqrt(a_bar_t) * x0_pred) / torch.sqrt(1 - a_bar_t)
        else:  # epsilon
            eps = model_output
            x0_pred = (x_t - torch.sqrt(1 - a_bar_t) * eps) / torch.sqrt(a_bar_t)
        
        # Compute sigma for stochasticity control
        sigma = eta * torch.sqrt((1 - a_bar_prev) / (1 - a_bar_t)) * torch.sqrt(1 - a_bar_t / a_bar_prev)
        
        # Deterministic direction
        dir_xt = torch.sqrt(1 - a_bar_prev - sigma**2) * eps
        
        # Random noise (only if eta > 0 and not at final step)
        if eta > 0 and t_prev >= 0:
            noise = torch.randn_like(x_t)
        else:
            noise = torch.zeros_like(x_t)
        
        # DDIM update
        x_prev = torch.sqrt(a_bar_prev) * x0_pred + dir_xt + sigma * noise
        
        return x_prev

    @torch.no_grad()
    def sample(self, shape: Tuple[int, int], condition: torch.Tensor = None, cell_type_id: torch.Tensor = None, guidance_scale: float = 0.5, 
               use_ddim: bool = True, ddim_steps: int = 50, ddim_eta: float = 0.0) -> torch.Tensor:
        """
        Sample to generate clean data (correct conditional diffusion version)
        
        ✅ Key changes (solutions 1+2):
        - Inference process: given degraded data (condition), generate clean data
        - Start from pure noise, denoise step-by-step, using the condition to guide the entire process
        
        Inference workflow:
        1. Initialization: x = pure noise
        2. Iterative denoising: use degraded data (condition) to guide each step
        3. Output: clean data
        
        Args:
            shape: output shape (batch_size, dim)
            condition: degraded data (required for conditional generation!)
            cell_type_id: cell type IDs
            guidance_scale: guidance strength (only for unconditional models)
            use_ddim: whether to use DDIM sampling (faster, deterministic)
            ddim_steps: number of DDIM steps (fewer is faster)
            ddim_eta: stochasticity parameter (0=deterministic, 1=random like DDPM)
        
        Returns:
            Generated clean data (B, D)
        """
        x = torch.randn(shape, device=self.device)
        
        if use_ddim:
            # DDIM sampling with reduced steps
            step_size = self.timesteps // ddim_steps
            time_steps = list(range(0, self.timesteps, step_size))
            time_steps = list(reversed(time_steps))
            
            for i, t in enumerate(time_steps):
                t_prev = time_steps[i + 1] if i + 1 < len(time_steps) else -1
                
                # Pass condition depending on model type
                if self.is_conditional:
                    x = self.ddim_sample_step(x, t, t_prev, cond=condition, cell_type_id=cell_type_id, eta=ddim_eta)
                else:
                    x = self.ddim_sample_step(x, t, t_prev, eta=ddim_eta)
                    # Unconditional model: use external guidance
                    if condition is not None and guidance_scale > 0:
                        progress = i / len(time_steps)
                        adaptive_scale = guidance_scale * (0.8 - 0.6 * progress)
                        x = x + adaptive_scale * (condition - x)
        else:
            # Original DDPM sampling
            for i, t in enumerate(reversed(range(self.timesteps))):
                # Pass condition depending on model type
                if self.is_conditional:
                    x = self.p_sample(x, t, cond=condition, cell_type_id=cell_type_id)
                else:
                    x = self.p_sample(x, t)
                    # Unconditional model: use external guidance
                    if condition is not None and guidance_scale > 0:
                        progress = i / self.timesteps
                        adaptive_scale = guidance_scale * (0.8 - 0.6 * progress)
                        x = x + adaptive_scale * (condition - x)
        
        return x 