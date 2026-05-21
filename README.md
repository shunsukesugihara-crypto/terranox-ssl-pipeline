# Terranox AI — Uranium Discovery PoC

## What it does
Finds unusual spots in satellite images that could be uranium deposits — no labeled data needed, the AI teaches itself.

## How to use

```bash
# 1. Install
pip install -r requirements.txt

# 2. Drop .tif satellite tiles into data/tiles/

# 3. Train
python main.py --tile_dir data/tiles --in_channels 4 --epochs 100
```

Results → `checkpoints/` (model) and `outputs/training_curves.png`.

## File map

| File | Does |
|---|---|
| `dataset.py` | Reads GeoTIFF tiles |
| `preprocessing.py` | Random augmentations for SSL |
| `simclr.py` | ResNet + projection head |
| `trainer.py` | NT-Xent training loop |
| `visualization.py` | Heatmaps, band plots, embeddings |
| `main.py` | Runs everything |

## Tech Stack
- **Deep Learning:** PyTorch, torchvision
- **Geospatial:** Rasterio, GeoPandas
- **SSL Method:** SimCLR (self-supervised, no labels required)
