from typing import Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os


class ExpressionPairDataset(Dataset):
    """Load paired (x: degraded, y: clean) from npz with keys 'x', 'y'.
    Shapes: (num_samples, num_genes)
    """
    def __init__(self, npz_path: str):
        super().__init__()
        data = np.load(npz_path)
        self.x = data['x'].astype(np.float32)
        self.y = data['y'].astype(np.float32)
        assert self.x.shape == self.y.shape

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.x[idx]), torch.from_numpy(self.y[idx])


class ExpressionPairWithCellTypeDataset(Dataset):
    """Load paired (x, y) + cell_type_id from npz and npy files.
    
    Args:
        npz_path: Path to .npz file with 'x' and 'y' arrays
        cell_type_ids_path: Path to .npy file with cell type IDs (optional)
    """
    def __init__(self, npz_path: str, cell_type_ids_path: str = None):
        super().__init__()
        data = np.load(npz_path)
        self.x = data['x'].astype(np.float32)
        self.y = data['y'].astype(np.float32)
        assert self.x.shape == self.y.shape
        
        # Load cell type IDs if available
        if cell_type_ids_path is not None and os.path.exists(cell_type_ids_path):
            self.cell_type_ids = np.load(cell_type_ids_path).astype(np.int64)
            assert len(self.cell_type_ids) == len(self.x), \
                f"Cell type IDs length ({len(self.cell_type_ids)}) != data length ({len(self.x)})"
        else:
            # Use -1 as placeholder if no cell type info
            self.cell_type_ids = np.full(len(self.x), -1, dtype=np.int64)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (x, y, cell_type_id)"""
        return (
            torch.from_numpy(self.x[idx]),
            torch.from_numpy(self.y[idx]),
            torch.tensor(self.cell_type_ids[idx], dtype=torch.long)
        )


def create_loader(npz_path: str, batch_size: int, shuffle: bool, num_workers: int = 0) -> DataLoader:
    ds = ExpressionPairDataset(npz_path)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def create_loader_with_celltype(
    npz_path: str, 
    cell_type_ids_path: str = None,
    batch_size: int = 32, 
    shuffle: bool = False, 
    num_workers: int = 0
) -> DataLoader:
    """Create DataLoader that returns (x, y, cell_type_id) tuples."""
    ds = ExpressionPairWithCellTypeDataset(npz_path, cell_type_ids_path)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers) 