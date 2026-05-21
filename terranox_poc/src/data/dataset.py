import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class GeospatialTileDataset(Dataset):
    """
    Loads multi-spectral GeoTIFF tiles from a directory.

    Each tile is returned as a float32 tensor of shape (C, H, W),
    normalized to [0, 1] per-band using the dataset-level min/max.

    For SSL training two augmented views of each tile are returned.
    """

    def __init__(
        self,
        tile_dir: str | Path,
        transform: Optional[Callable] = None,
        ssl_mode: bool = True,
        bands: Optional[List[int]] = None,
    ):
        self.tile_dir = Path(tile_dir)
        self.transform = transform
        self.ssl_mode = ssl_mode
        self.bands = bands  # 1-indexed band selection; None = all bands

        self.tile_paths: List[Path] = sorted(
            p for p in self.tile_dir.rglob("*.tif") if p.is_file()
        )
        if not self.tile_paths:
            raise FileNotFoundError(f"No .tif files found in {self.tile_dir}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_tile(self, path: Path) -> np.ndarray:
        """Return float32 array (C, H, W) clipped and normalised to [0,1]."""
        with rasterio.open(path) as src:
            if self.bands is not None:
                data = src.read(self.bands)
            else:
                data = src.read()

        data = data.astype(np.float32)

        # per-band min-max normalisation
        for c in range(data.shape[0]):
            band = data[c]
            lo, hi = band.min(), band.max()
            if hi > lo:
                data[c] = (band - lo) / (hi - lo)
            else:
                data[c] = np.zeros_like(band)

        return data  # (C, H, W)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.tile_paths)

    def __getitem__(self, idx: int):
        arr = self._load_tile(self.tile_paths[idx])
        tensor = torch.from_numpy(arr)  # (C, H, W)

        if self.ssl_mode and self.transform is not None:
            view1 = self.transform(tensor)
            view2 = self.transform(tensor)
            return view1, view2

        if self.transform is not None:
            tensor = self.transform(tensor)

        return tensor

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def get_geo_metadata(self, idx: int) -> dict:
        """Return CRS, transform, and bounds for tile at *idx*."""
        with rasterio.open(self.tile_paths[idx]) as src:
            return {
                "crs": src.crs,
                "transform": src.transform,
                "bounds": src.bounds,
                "n_bands": src.count,
                "width": src.width,
                "height": src.height,
            }

    def get_band_statistics(self, idx: int) -> List[dict]:
        """Return per-band mean, std, min, max for a single tile."""
        with rasterio.open(self.tile_paths[idx]) as src:
            stats = []
            for b in range(1, src.count + 1):
                band = src.read(b).astype(np.float64)
                stats.append(
                    {
                        "band": b,
                        "mean": float(band.mean()),
                        "std": float(band.std()),
                        "min": float(band.min()),
                        "max": float(band.max()),
                    }
                )
        return stats


def build_dataloaders(
    tile_dir: str | Path,
    transform: Optional[Callable],
    batch_size: int = 32,
    val_split: float = 0.1,
    num_workers: int = 4,
    seed: int = 42,
    bands: Optional[List[int]] = None,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Split the tile directory into train/val DataLoaders."""
    dataset = GeospatialTileDataset(tile_dir, transform=transform, ssl_mode=True, bands=bands)

    n_val = max(1, int(len(dataset) * val_split))
    n_train = len(dataset) - n_val

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val], generator=gen)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader
