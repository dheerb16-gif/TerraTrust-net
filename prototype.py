"""
MINIMAL PROTOTYPE — IR Colorization (ISRO BAH 2026, PS27)
============================================================
Scope: proof-of-concept. Trains a shared-encoder model with TWO branches --
super-resolution (self-supervised) and land-cover (NDVI/NDWI-supervised) --
where the SR output feeds into a FiLM-conditioned colorization decoder.
Trained on patches cut from your single Landsat 9 scene.

NOT included in this version (by design, for time):
  - Self-check consistency loop / trust map
  - Multi-scene training
These remain the "next phase if shortlisted" items for your proposal.

SR APPROACH (self-supervised, no extra data needed):
  Each real IR patch is treated as the SHARP TARGET. We synthetically
  degrade it (blur + downsample + upsample back) to create a BLURRY INPUT.
  The network learns blurry -> sharp, then the sharp prediction feeds into
  colorization -- exactly mirroring the real-world gap between Landsat's
  delivered 30m thermal product and its native 100m sensor resolution.

USAGE
-----
1. Make sure eda.py has already run successfully at least once in this folder
   (we reuse the same DATA_DIR / SCENE_PREFIX / band-loading logic).
2. Run: python prototype.py
3. Outputs land in ./prototype_outputs/
   - sample_patches.png   : sanity check of extracted patches
   - training_curve.png   : loss over epochs (now 3 curves: total, color, SR)
   - prediction_sample.png: IR input -> SR sharpened -> predicted RGB -> real RGB
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter, zoom
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DATA_DIR = "."
SCENE_PREFIX = "LC09_L2SP_148047_20260115_20260116_02_T1"
OUTPUT_DIR = "./prototype_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PATCH_SIZE = 128
STRIDE = 96            # overlap between patches (smaller stride = more patches)
DOWNSAMPLE_FACTOR = 2  # matches eda.py, keeps RAM manageable
NUM_CLASSES = 3        # water, vegetation, other
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-3
SR_DEGRADE_FACTOR = 4  # how much to downsample-then-upsample for the blurry SR input
SR_LOSS_WEIGHT = 0.3    # lowered from 1.0 -- SR converges much faster than colorization,
                        # so giving it equal weight was starving colorization of gradient signal
LANDCOVER_LOSS_WEIGHT = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

BAND_FILES = {
    "blue":    f"{SCENE_PREFIX}_SR_B2.TIF",
    "green":   f"{SCENE_PREFIX}_SR_B3.TIF",
    "red":     f"{SCENE_PREFIX}_SR_B4.TIF",
    "nir":     f"{SCENE_PREFIX}_SR_B5.TIF",
    "thermal": f"{SCENE_PREFIX}_ST_B10.TIF",
}


# ---------------------------------------------------------------------------
# STAGE 1: LOAD + SCALE (same logic as eda.py)
# ---------------------------------------------------------------------------
def load_band(path, downsample_factor=1):
    with rasterio.open(path) as src:
        if downsample_factor > 1:
            out_shape = (src.height // downsample_factor, src.width // downsample_factor)
            arr = src.read(1, out_shape=out_shape, resampling=Resampling.bilinear).astype(np.float32)
        else:
            arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None:
            arr[arr == nodata] = np.nan
    return arr


def scale_sr_band(arr):
    return arr * 0.0000275 - 0.2


def scale_st_band(arr):
    return arr * 0.00341802 + 149.0


def degrade_for_sr(sharp_patch, factor=SR_DEGRADE_FACTOR):
    """Creates a blurry, low-quality version of a sharp IR patch by
    blurring then downsampling-and-upsampling back to the same size.
    This simulates the gap between Landsat's native 100m thermal sensor
    and its delivered, resampled 30m product -- the sharp_patch IS the
    self-supervised target; this function produces the model's INPUT."""
    blurred = gaussian_filter(sharp_patch, sigma=1.2)
    h, w = blurred.shape
    small = zoom(blurred, 1.0 / factor, order=1)
    restored_size = zoom(small, (h / small.shape[0], w / small.shape[1]), order=1)
    # zoom's output size can be off by a pixel due to rounding; force exact match
    if restored_size.shape != sharp_patch.shape:
        restored_size = restored_size[:sharp_patch.shape[0], :sharp_patch.shape[1]]
        if restored_size.shape != sharp_patch.shape:
            pad_h = sharp_patch.shape[0] - restored_size.shape[0]
            pad_w = sharp_patch.shape[1] - restored_size.shape[1]
            restored_size = np.pad(restored_size, ((0, max(pad_h, 0)), (0, max(pad_w, 0))), mode="edge")
    return restored_size.astype(np.float32)


def compute_ndvi(nir, red):
    return (nir - red) / (nir + red + 1e-6)


def compute_ndwi(green, nir):
    return (green - nir) / (green + nir + 1e-6)


print("=" * 70)
print("STAGE 1: LOADING AND SCALING SCENE")
print("=" * 70)

bands_raw = {}
for name, fname in BAND_FILES.items():
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"[STOP] Missing band file: {path}. Check DATA_DIR/SCENE_PREFIX.")
    bands_raw[name] = load_band(path, downsample_factor=DOWNSAMPLE_FACTOR)
    print(f"  Loaded {name}: shape={bands_raw[name].shape}")

bands_scaled = {k: scale_sr_band(bands_raw[k]) for k in ["blue", "green", "red", "nir"]}
thermal_celsius = scale_st_band(bands_raw["thermal"]) - 273.15

def make_rgb_composite(bands_scaled, clip_percentile=(2, 98)):
    """Percentile-stretch each channel. Without this, raw scaled reflectance
    values are too dark/flat to be a meaningful colorization target."""
    rgb = np.dstack([bands_scaled["red"], bands_scaled["green"], bands_scaled["blue"]])
    rgb = np.clip(rgb, 0, 1)
    stretched = np.zeros_like(rgb)
    for i in range(3):
        ch = rgb[:, :, i]
        lo, hi = np.nanpercentile(ch, clip_percentile)
        stretched[:, :, i] = np.clip((ch - lo) / (hi - lo + 1e-6), 0, 1)
    return stretched


rgb = make_rgb_composite(bands_scaled)

ndvi = compute_ndvi(bands_scaled["nir"], bands_scaled["red"])
ndwi = compute_ndwi(bands_scaled["green"], bands_scaled["nir"])

valid_mask = (ndvi >= -1) & (ndvi <= 1) & (ndwi >= -1) & (ndwi <= 1)
ndvi[~valid_mask] = np.nan
ndwi[~valid_mask] = np.nan

# Normalize IR (thermal) to roughly 0-1 for stable training, using valid-pixel percentiles
ir_valid = thermal_celsius[~np.isnan(thermal_celsius)]
ir_lo, ir_hi = np.nanpercentile(ir_valid, [1, 99])
ir_normalized = np.clip((thermal_celsius - ir_lo) / (ir_hi - ir_lo + 1e-6), 0, 1)

print(f"  Scene fully loaded and scaled. IR normalized range check: "
      f"{np.nanmin(ir_normalized):.2f} to {np.nanmax(ir_normalized):.2f}")

# ---------------------------------------------------------------------------
# STAGE 2: PSEUDO-LABEL MASK (land-cover classes from NDVI/NDWI)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STAGE 2: GENERATING PSEUDO-LABEL LAND-COVER MASK")
print("=" * 70)

# Class 0 = water, 1 = vegetation, 2 = other
landcover = np.full(ndvi.shape, 2, dtype=np.int64)  # default: other
landcover[ndwi > 0.0] = 0      # water
landcover[ndvi > 0.3] = 1      # vegetation (applied after water so veg threshold can override ambiguous edge cases)
landcover[np.isnan(ndvi) | np.isnan(ndwi)] = -1  # invalid, will be excluded from patches

unique, counts = np.unique(landcover[landcover != -1], return_counts=True)
class_names = {0: "water", 1: "vegetation", 2: "other"}
for u, c in zip(unique, counts):
    print(f"  Class {u} ({class_names[u]}): {c} pixels")

# ---------------------------------------------------------------------------
# STAGE 3: PATCH EXTRACTION
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STAGE 3: EXTRACTING PATCHES")
print("=" * 70)

H, W = ir_normalized.shape
patches_ir_blurry, patches_ir_sharp, patches_rgb, patches_landcover = [], [], [], []

for y in range(0, H - PATCH_SIZE, STRIDE):
    for x in range(0, W - PATCH_SIZE, STRIDE):
        ir_sharp_patch = ir_normalized[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
        rgb_patch = rgb[y:y+PATCH_SIZE, x:x+PATCH_SIZE, :]
        lc_patch = landcover[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

        # Skip patches that are mostly invalid/nodata
        if np.isnan(ir_sharp_patch).mean() > 0.1 or (lc_patch == -1).mean() > 0.3:
            continue
        if np.isnan(rgb_patch).any():
            continue

        ir_sharp_clean = np.nan_to_num(ir_sharp_patch, nan=0.0)
        ir_blurry_clean = degrade_for_sr(ir_sharp_clean)

        patches_ir_sharp.append(ir_sharp_clean)
        patches_ir_blurry.append(ir_blurry_clean)
        patches_rgb.append(np.nan_to_num(rgb_patch, nan=0.0))
        patches_landcover.append(np.where(lc_patch == -1, 2, lc_patch))  # treat residual invalid as "other"

patches_ir_blurry = np.array(patches_ir_blurry, dtype=np.float32)
patches_ir_sharp = np.array(patches_ir_sharp, dtype=np.float32)
patches_rgb = np.array(patches_rgb, dtype=np.float32)
patches_landcover = np.array(patches_landcover, dtype=np.int64)

print(f"  Extracted {len(patches_ir_sharp)} usable patches of size {PATCH_SIZE}x{PATCH_SIZE}")
print(f"  Each patch has a self-supervised (blurry_input -> sharp_target) SR pair")

if len(patches_ir_sharp) < 20:
    raise RuntimeError(
        f"[STOP] Only {len(patches_ir_sharp)} valid patches found -- too few to train on. "
        f"Try reducing PATCH_SIZE, reducing STRIDE, or relaxing the nodata thresholds above."
    )

# Save a quick visual sanity check of a few patches -- now showing the SR pair too
fig, axes = plt.subplots(3, 4, figsize=(14, 10))
for i in range(4):
    idx = np.random.randint(0, len(patches_ir_sharp))
    axes[0, i].imshow(patches_ir_blurry[idx], cmap="inferno")
    axes[0, i].set_title(f"Blurry IR input #{idx}")
    axes[0, i].axis("off")
    axes[1, i].imshow(patches_ir_sharp[idx], cmap="inferno")
    axes[1, i].set_title(f"Sharp IR target #{idx}")
    axes[1, i].axis("off")
    axes[2, i].imshow(patches_rgb[idx])
    axes[2, i].set_title(f"RGB target #{idx}")
    axes[2, i].axis("off")
fig.suptitle("Sample extracted patches: SR pair + RGB target (sanity check)")
fig.savefig(os.path.join(OUTPUT_DIR, "sample_patches.png"), dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved sanity-check figure: {OUTPUT_DIR}/sample_patches.png")

# ---------------------------------------------------------------------------
# STAGE 4: DATASET / DATALOADER
# ---------------------------------------------------------------------------
class IRColorizationDataset(Dataset):
    def __init__(self, ir_blurry, ir_sharp, rgb_patches, lc_patches):
        self.ir_blurry = ir_blurry
        self.ir_sharp = ir_sharp
        self.rgb = rgb_patches
        self.lc = lc_patches

    def __len__(self):
        return len(self.ir_blurry)

    def __getitem__(self, idx):
        ir_b = torch.from_numpy(self.ir_blurry[idx]).unsqueeze(0).float()  # [1, H, W] -- model input
        ir_s = torch.from_numpy(self.ir_sharp[idx]).unsqueeze(0).float()   # [1, H, W] -- SR target
        rgb = torch.from_numpy(self.rgb[idx]).permute(2, 0, 1).float()     # [3, H, W]
        lc = torch.from_numpy(self.lc[idx]).long()                        # [H, W]
        return ir_b, ir_s, rgb, lc


n_total = len(patches_ir_sharp)
n_train = int(n_total * 0.85)
indices = np.random.permutation(n_total)
train_idx, val_idx = indices[:n_train], indices[n_train:]

train_ds = IRColorizationDataset(
    patches_ir_blurry[train_idx], patches_ir_sharp[train_idx],
    patches_rgb[train_idx], patches_landcover[train_idx]
)
val_ds = IRColorizationDataset(
    patches_ir_blurry[val_idx], patches_ir_sharp[val_idx],
    patches_rgb[val_idx], patches_landcover[val_idx]
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"\n  Train patches: {len(train_ds)}  |  Val patches: {len(val_ds)}")

# ---------------------------------------------------------------------------
# STAGE 5: MODEL — shared encoder, land-cover head, FiLM, colorization decoder
# ---------------------------------------------------------------------------
class SharedEncoder(nn.Module):
    """Small CNN encoder. Downsamples by 4x total (two stride-2 convs)."""
    def __init__(self, base_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base_ch, 3, stride=1, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, stride=2, padding=1), nn.ReLU(inplace=True),     # H/2
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1), nn.ReLU(inplace=True), # H/4
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, stride=1, padding=1), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)  # [B, base_ch*2, H/4, W/4]


class LandCoverHead(nn.Module):
    """Predicts per-pixel land-cover class probabilities from shared features."""
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, 1),
        )

    def forward(self, features):
        return self.net(features)  # [B, num_classes, H/4, W/4] -- logits


class FiLMGenerator(nn.Module):
    """Maps land-cover class probabilities to per-location gamma/beta for the decoder."""
    def __init__(self, num_classes, target_ch):
        super().__init__()
        self.gamma_net = nn.Conv2d(num_classes, target_ch, 1)
        self.beta_net = nn.Conv2d(num_classes, target_ch, 1)

    def forward(self, landcover_probs):
        gamma = self.gamma_net(landcover_probs)
        beta = self.beta_net(landcover_probs)
        return gamma, beta


class SRDecoder(nn.Module):
    """Upsamples shared features back to full resolution, predicting a
    sharpened single-channel IR image. Exposes its FULL-RESOLUTION
    intermediate features (before the final 1-channel projection) so the
    colorization decoder can take them as input -- this is what makes
    colorization genuinely SEQUENTIAL after SR, not just parallel branches
    sharing an encoder, matching the proposed architecture diagram."""
    def __init__(self, in_ch, feat_ch=32):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(in_ch, feat_ch, 4, stride=2, padding=1)   # H/4 -> H/2
        self.act1 = nn.ReLU(inplace=True)
        self.up2 = nn.ConvTranspose2d(feat_ch, feat_ch, 4, stride=2, padding=1) # H/2 -> H
        self.act2 = nn.ReLU(inplace=True)
        self.out_conv = nn.Conv2d(feat_ch, 1, 3, padding=1)

    def forward(self, features):
        x = self.up1(features)
        x = self.act1(x)
        x = self.up2(x)
        sr_features = self.act2(x)          # [B, feat_ch, H, W] -- full resolution, feeds colorization
        ir_sharp_pred = torch.sigmoid(self.out_conv(sr_features))  # [B, 1, H, W] -- the actual SR image, for SR loss
        return ir_sharp_pred, sr_features


class ColorizationDecoder(nn.Module):
    """Takes the SR branch's FULL-RESOLUTION features (not raw encoder
    features) as input -- this is the actual sequential dependency from
    the architecture diagram: colorize the SHARPENED representation, not
    the original blurry one. FiLM modulation is applied directly on these
    full-resolution features, since no further upsampling is needed here."""
    def __init__(self, sr_feat_ch, num_classes):
        super().__init__()
        self.refine1 = nn.Conv2d(sr_feat_ch, 32, 3, padding=1)
        self.act1 = nn.ReLU(inplace=True)
        self.refine2 = nn.Conv2d(32, 32, 3, padding=1)
        self.act2 = nn.ReLU(inplace=True)
        self.out_conv = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, sr_features, gamma, beta):
        x = self.refine1(sr_features)
        x = self.act1(x)
        # FiLM modulation: gamma/beta come from land-cover predictions (at H/4
        # resolution); resize to match x's full resolution before applying.
        gamma_resized = nn.functional.interpolate(gamma, size=x.shape[2:], mode="nearest")
        beta_resized = nn.functional.interpolate(beta, size=x.shape[2:], mode="nearest")
        x = x * gamma_resized + beta_resized   # <-- the actual FiLM operation
        x = self.refine2(x)
        x = self.act2(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)  # RGB in [0, 1]


class IRColorizationModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, base_ch=32):
        super().__init__()
        self.encoder = SharedEncoder(base_ch=base_ch)
        enc_out_ch = base_ch * 2
        self.sr_decoder = SRDecoder(enc_out_ch, feat_ch=base_ch)
        self.landcover_head = LandCoverHead(enc_out_ch, num_classes)
        self.film_gen = FiLMGenerator(num_classes, target_ch=base_ch)  # must match SR's feat_ch
        self.decoder = ColorizationDecoder(sr_feat_ch=base_ch, num_classes=num_classes)

    def forward(self, ir_blurry):
        features = self.encoder(ir_blurry)                       # [B, enc_out_ch, H/4, W/4]
        ir_sharp_pred, sr_features = self.sr_decoder(features)    # SR branch -> full-res image + features
        landcover_logits = self.landcover_head(features)          # land-cover from RAW encoder features
        landcover_probs = torch.softmax(landcover_logits, dim=1)
        gamma, beta = self.film_gen(landcover_probs)               # FiLM params, still at H/4
        rgb_pred = self.decoder(sr_features, gamma, beta)          # colorization runs on SR's output, FiLM-modulated
        return ir_sharp_pred, rgb_pred, landcover_logits


model = IRColorizationModel().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\n  Model created. Total parameters: {n_params:,}")

# ---------------------------------------------------------------------------
# STAGE 6: TRAINING LOOP
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STAGE 6: TRAINING")
print("=" * 70)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
color_loss_fn = nn.MSELoss()
sr_loss_fn = nn.MSELoss()
landcover_loss_fn = nn.CrossEntropyLoss()

train_losses, val_losses = [], []
train_color_losses, train_sr_losses = [], []

for epoch in range(EPOCHS):
    model.train()
    epoch_train_loss = 0.0
    epoch_color_loss = 0.0
    epoch_sr_loss = 0.0
    for ir_blurry, ir_sharp_target, rgb_target, lc_target in train_loader:
        ir_blurry = ir_blurry.to(DEVICE)
        ir_sharp_target = ir_sharp_target.to(DEVICE)
        rgb_target = rgb_target.to(DEVICE)
        lc_target = lc_target.to(DEVICE)

        ir_sharp_pred, rgb_pred, lc_logits = model(ir_blurry)

        # lc_logits is at H/4 resolution; downsample lc_target to match for loss computation
        lc_target_small = nn.functional.interpolate(
            lc_target.unsqueeze(1).float(), size=lc_logits.shape[2:], mode="nearest"
        ).squeeze(1).long()

        loss_color = color_loss_fn(rgb_pred, rgb_target)
        loss_sr = sr_loss_fn(ir_sharp_pred, ir_sharp_target)
        loss_landcover = landcover_loss_fn(lc_logits, lc_target_small)
        loss = loss_color + SR_LOSS_WEIGHT * loss_sr + LANDCOVER_LOSS_WEIGHT * loss_landcover

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_train_loss += loss.item()
        epoch_color_loss += loss_color.item()
        epoch_sr_loss += loss_sr.item()

    epoch_train_loss /= len(train_loader)
    epoch_color_loss /= len(train_loader)
    epoch_sr_loss /= len(train_loader)
    train_losses.append(epoch_train_loss)
    train_color_losses.append(epoch_color_loss)
    train_sr_losses.append(epoch_sr_loss)

    model.eval()
    epoch_val_loss = 0.0
    with torch.no_grad():
        for ir_blurry, ir_sharp_target, rgb_target, lc_target in val_loader:
            ir_blurry = ir_blurry.to(DEVICE)
            ir_sharp_target = ir_sharp_target.to(DEVICE)
            rgb_target = rgb_target.to(DEVICE)
            lc_target = lc_target.to(DEVICE)
            ir_sharp_pred, rgb_pred, lc_logits = model(ir_blurry)
            lc_target_small = nn.functional.interpolate(
                lc_target.unsqueeze(1).float(), size=lc_logits.shape[2:], mode="nearest"
            ).squeeze(1).long()
            loss_color = color_loss_fn(rgb_pred, rgb_target)
            loss_sr = sr_loss_fn(ir_sharp_pred, ir_sharp_target)
            loss_landcover = landcover_loss_fn(lc_logits, lc_target_small)
            epoch_val_loss += (loss_color + SR_LOSS_WEIGHT * loss_sr + LANDCOVER_LOSS_WEIGHT * loss_landcover).item()
    epoch_val_loss /= max(len(val_loader), 1)
    val_losses.append(epoch_val_loss)

    print(f"  Epoch {epoch+1}/{EPOCHS}  train_loss={epoch_train_loss:.4f}  "
          f"(color={epoch_color_loss:.4f}, sr={epoch_sr_loss:.4f})  val_loss={epoch_val_loss:.4f}")

# Save training curve -- now showing total, color, and SR loss separately
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(train_losses, label="Total train loss")
ax.plot(val_losses, label="Total val loss")
ax.plot(train_color_losses, label="Colorization loss", linestyle="--")
ax.plot(train_sr_losses, label="SR loss", linestyle="--")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Training curve (prototype, with SR branch)")
ax.legend()
fig.savefig(os.path.join(OUTPUT_DIR, "training_curve.png"), dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"\n  Saved: {OUTPUT_DIR}/training_curve.png")

# ---------------------------------------------------------------------------
# STAGE 7: SAMPLE PREDICTIONS — the actual visual result for your proposal
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STAGE 7: GENERATING SAMPLE PREDICTIONS")
print("=" * 70)

model.eval()
n_samples = 4
fig, axes = plt.subplots(n_samples, 4, figsize=(12, 3 * n_samples))
with torch.no_grad():
    sample_indices = np.random.choice(len(val_ds), size=min(n_samples, len(val_ds)), replace=False)
    for row, idx in enumerate(sample_indices):
        ir_blurry, ir_sharp_target, rgb_target, _ = val_ds[idx]
        ir_batch = ir_blurry.unsqueeze(0).to(DEVICE)
        ir_sharp_pred, rgb_pred, _ = model(ir_batch)
        ir_sharp_pred_np = ir_sharp_pred.squeeze(0).squeeze(0).cpu().numpy()
        rgb_pred_np = rgb_pred.squeeze(0).permute(1, 2, 0).cpu().numpy()

        axes[row, 0].imshow(ir_blurry.squeeze(0).numpy(), cmap="inferno")
        axes[row, 0].set_title("Blurry IR input")
        axes[row, 0].axis("off")
        axes[row, 1].imshow(ir_sharp_pred_np, cmap="inferno")
        axes[row, 1].set_title("SR sharpened (predicted)")
        axes[row, 1].axis("off")
        axes[row, 2].imshow(rgb_pred_np)
        axes[row, 2].set_title("Predicted RGB")
        axes[row, 2].axis("off")
        axes[row, 3].imshow(rgb_target.permute(1, 2, 0).numpy())
        axes[row, 3].set_title("Real RGB (target)")
        axes[row, 3].axis("off")

fig.suptitle("Prototype results: blurry IR -> SR sharpened -> predicted colorization vs ground truth")
fig.savefig(os.path.join(OUTPUT_DIR, "prediction_sample.png"), dpi=120, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {OUTPUT_DIR}/prediction_sample.png")

print("\nDone. This prototype now includes:")
print("  - Shared encoder feeding BOTH the SR branch and land-cover branch")
print("  - Self-supervised SR (blurry->sharp, degraded from real IR patches)")
print("  - FiLM-conditioned colorization using NDVI/NDWI-derived land-cover")
print("Still missing (next phase if shortlisted):")
print("  - Self-check consistency loop / trust map")
print("  - Multi-scene training")