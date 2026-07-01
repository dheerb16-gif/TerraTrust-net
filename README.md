# TerraTrust-Net

**Semantic-guided infrared-to-RGB satellite image colorization with self-verified trust maps**

Built by **Team Voyagers-1** (Delhi Technological University) for ISRO Bharatiya Antariksh Hackathon 2026 — Problem Statement: *Infrared image colorization and enhancement for improved object interpretation.*

> ⚠️ Confirm the exact PS code (PS-10 vs PS27) against the official BAH 2026 problem statement list before citing it here — our own materials have listed both at different points.

---

## Overview

TerraTrust-Net is a multi-task CNN that takes a single-channel, low-resolution thermal infrared satellite tile and produces:

1. A **super-resolved** version of the thermal input
2. A **per-pixel land-cover classification** (water / vegetation / urban / soil-barren / other)
3. A **colorized RGB image**, generated with FiLM conditioning so that color choices are guided by predicted land-cover rather than temperature alone
4. A **pixel-wise trust map**, produced by re-classifying the generated RGB and comparing it (via KL-divergence) against the original land-cover prediction

The whole pipeline is trained with **zero manual labeling** — land-cover supervision is self-derived from NDVI/NDWI computed on the optical bands of the same Landsat scene, and super-resolution supervision comes from self-degraded/self-restored pairs of the same real high-res data.

```
IR tile → Shared CNN Encoder → ┬─ Enhancer Branch ────→ Sharpened IR
                                 ├─ Land-Cover Branch ──→ Land-cover map (NDVI/NDWI supervised)
                                 └─ FiLM Colorization ──→ Colorized RGB
                                                              │
                                                    Self-Check Loop (re-classify + compare)
                                                              │
                                                        Trust Map (confidence)
```

## Repository Structure

```
terratrust-net/
├── data/
│   ├── raw/                  # Landsat 9 Collection-2 Level-2 scenes (gitignored — see Data section)
│   └── processed/            # NDVI/NDWI, scaled reflectance/LST, patches (gitignored)
├── notebooks/
│   └── eda_landsat.ipynb     # Exploratory analysis (or eda_landsat.py if scripted)
├── src/
│   ├── data/
│   │   ├── preprocessing.py  # DN → physical unit scaling, NDVI/NDWI computation
│   │   └── dataset.py        # PyTorch Dataset/DataLoader, patch extraction
│   ├── models/
│   │   ├── encoder.py        # Shared CNN encoder
│   │   ├── enhancer.py       # Super-resolution branch
│   │   ├── land_cover.py     # Land-cover classification branch
│   │   ├── colorization.py   # FiLM-conditioned colorization decoder
│   │   └── self_check.py     # Re-classification + trust map generation
│   ├── losses.py             # L_SR, L_LC, L_COL, L_CONS and combined loss
│   ├── train.py               # Training loop
│   └── inference.py           # End-to-end inference: IR tile → SR + land-cover + RGB + trust map
├── configs/
│   └── default.yaml           # Hyperparameters, paths, training config
├── outputs/                   # Sample predictions, checkpoints (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

*(Adjust the tree above to match your actual file names before committing — this is a suggested structure based on the architecture, not a scan of your local files.)*

## Data

- **Source:** [USGS EarthExplorer](https://earthexplorer.usgs.gov/) — Landsat 9 Collection-2 Level-2 imagery
- **Scaling:** Surface reflectance = `DN × 0.0000275 − 0.2`; Surface temperature (LST) = `DN × 0.00341802 + 149.0`
- **Labels:** NDVI/NDWI computed directly from optical bands, thresholded into land-cover classes — no hand annotation
- Raw and processed data are **not committed** to this repo (see `.gitignore`). Document your download steps here once finalized, e.g.:
  ```
  # Example — replace with your actual scene ID(s)
  python src/data/preprocessing.py --scene-id LC09_... --out data/processed/
  ```

## Setup

```bash
git clone https://github.com/<your-username>/terratrust-net.git
cd terratrust-net
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Requires a CUDA-capable GPU for reasonable training times (developed on an RTX 3050).

## Usage

```bash
# 1. Preprocess a scene (scaling, NDVI/NDWI, patch extraction)
python src/data/preprocessing.py --input data/raw/<scene> --output data/processed/

# 2. Train
python src/train.py --config configs/default.yaml

# 3. Run inference on a new IR tile
python src/inference.py --checkpoint outputs/checkpoints/<ckpt>.pt --input <ir_tile.tif> --output outputs/
```

*(Update flags/paths to match your actual scripts.)*

## Current Status

- ✅ EDA complete on a real Landsat 9 Mumbai scene — confirmed vegetation runs +5.5 to +6.2°C warmer than water/other surfaces, justifying land-cover conditioning
- ✅ NDVI/NDWI-derived land-cover labeling pipeline working
- ✅ Proof-of-concept trained: 177 patches, single scene, 30 epochs — correct spatial structure in predicted colors, with the color-saturation gap typical of MSE-trained colorization at this scale
- ⬜ Full-scale training across multiple scenes (planned)
- ⬜ Self-check loop / trust map — full training-time integration and evaluation
- ⬜ Quantitative evaluation metrics (PSNR/SSIM for SR, IoU for land-cover, colorization fidelity)

## Team — Voyagers-1

| Role | Name |
|---|---|
| Team Lead | Dheer Bhardwaj |
| Member | Pratyaksh |
| Member | Mahi Kataria |
| Member | Rashi Sharma |

Delhi Technological University

## Reference

Liu, Fu, Han, Shao, Liu (2018) — *Single Satellite Imagery Simultaneous Super-resolution and Colorization using Multi-task Deep Neural Networks*, J. Vis. Commun. Image Represent.

## License

*(Add a license once the team decides — MIT is a common default for hackathon code.)*
