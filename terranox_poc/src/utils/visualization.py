"""
Visualization helpers for multi-spectral geospatial tiles and SSL embeddings.
"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Band visualisation
# ---------------------------------------------------------------------------

def plot_spectral_bands(
    tile: np.ndarray | torch.Tensor,
    band_names: Optional[List[str]] = None,
    title: str = "Spectral Bands",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Plot each band of a (C, H, W) tile as a greyscale image.
    """
    if isinstance(tile, torch.Tensor):
        tile = tile.cpu().numpy()

    c = tile.shape[0]
    cols = min(c, 4)
    rows = (c + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).flatten()

    for i in range(c):
        ax = axes[i]
        band = tile[i]
        im = ax.imshow(band, cmap="gray", vmin=0, vmax=1)
        label = band_names[i] if band_names and i < len(band_names) else f"Band {i + 1}"
        ax.set_title(label, fontsize=9)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for j in range(c, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=12, y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_rgb_composite(
    tile: np.ndarray | torch.Tensor,
    rgb_bands: Tuple[int, int, int] = (0, 1, 2),
    title: str = "RGB Composite",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Render a false-colour RGB composite from three selected bands."""
    if isinstance(tile, torch.Tensor):
        tile = tile.cpu().numpy()

    r, g, b = rgb_bands
    rgb = np.stack([tile[r], tile[g], tile[b]], axis=-1)
    rgb = np.clip(rgb, 0, 1)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(rgb)
    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Anomaly map
# ---------------------------------------------------------------------------

def plot_anomaly_map(
    anomaly_scores: np.ndarray,
    background: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    title: str = "Anomaly Score Map",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Display a 2-D anomaly score map.

    Args:
        anomaly_scores: (H, W) array of scalar anomaly scores.
        background:     Optional (H, W) greyscale image shown underneath.
        threshold:      If provided, overlay a contour at this score level.
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    if background is not None:
        ax.imshow(background, cmap="gray", alpha=0.5)

    im = ax.imshow(anomaly_scores, cmap="hot", alpha=0.8 if background is not None else 1.0)
    plt.colorbar(im, ax=ax, label="Anomaly score")

    if threshold is not None:
        ax.contour(anomaly_scores, levels=[threshold], colors="cyan", linewidths=1.5)

    ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history: dict,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(history["train_loss"], label="Train loss")
    if history.get("val_loss"):
        ax.plot(history["val_loss"], label="Val loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("NT-Xent loss")
    ax.set_title("SimCLR Training Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Embedding visualisation (t-SNE / PCA)
# ---------------------------------------------------------------------------

def plot_embeddings_2d(
    embeddings: np.ndarray,
    labels: Optional[np.ndarray] = None,
    method: str = "pca",
    title: str = "Embedding Space",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Project high-dimensional embeddings to 2-D using PCA or t-SNE.

    Args:
        embeddings: (N, D) array of feature vectors.
        labels:     Optional (N,) integer cluster/class labels for colouring.
        method:     'pca' or 'tsne'.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    if method == "tsne":
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings) - 1))
    else:
        reducer = PCA(n_components=2)

    coords = reducer.fit_transform(embeddings)  # (N, 2)

    fig, ax = plt.subplots(figsize=(7, 7))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=labels if labels is not None else "steelblue",
        cmap="tab10" if labels is not None else None,
        s=10,
        alpha=0.7,
    )
    if labels is not None:
        plt.colorbar(scatter, ax=ax, label="Cluster")

    ax.set_title(f"{title} ({method.upper()})")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
