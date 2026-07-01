"""
EDA Script — Landsat 9 IR Colorization Hackathon (ISRO BAH 2026)
LOCAL / VS CODE VERSION — consolidated, single-file, with diagnostics
==================================================================

USAGE
-----
1. Place your 5 downloaded TIFF files in the folder set as DATA_DIR below.
2. Update SCENE_PREFIX if your scene ID ever changes.
3. Run this entire file (not cell-by-cell): in VS Code, right-click -> "Run Python File in Terminal"
   or use the Run button.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.enums import Resampling

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DATA_DIR = "."          # <-- update this to your local folder path
SCENE_PREFIX = "LC09_L2SP_148047_20260115_20260116_02_T1"
OUTPUT_DIR = "./eda_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

BAND_FILES = {
    "blue":    f"{SCENE_PREFIX}_SR_B2.TIF",
    "green":   f"{SCENE_PREFIX}_SR_B3.TIF",
    "red":     f"{SCENE_PREFIX}_SR_B4.TIF",
    "nir":     f"{SCENE_PREFIX}_SR_B5.TIF",
    "thermal": f"{SCENE_PREFIX}_ST_B10.TIF",
}


# ---------------------------------------------------------------------------
# LOADING
# ---------------------------------------------------------------------------
def load_band(path, downsample_factor=1):
    """Load a single-band GeoTIFF as a numpy array, masking out nodata.
    downsample_factor > 1 reduces resolution on load to save RAM."""
    with rasterio.open(path) as src:
        if downsample_factor > 1:
            out_shape = (src.height // downsample_factor, src.width // downsample_factor)
            arr = src.read(1, out_shape=out_shape, resampling=Resampling.bilinear).astype(np.float32)
        else:
            arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        profile = src.profile
        if nodata is not None:
            arr[arr == nodata] = np.nan
    return arr, profile


def load_all_bands(data_dir, band_files, downsample_factor=1):
    bands, profiles = {}, {}
    for name, fname in band_files.items():
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            print(f"  [MISSING] {name}: expected file not found at {path}")
            continue
        arr, profile = load_band(path, downsample_factor=downsample_factor)
        bands[name] = arr
        profiles[name] = profile
        print(f"  [OK] {name}: shape={arr.shape}, dtype={arr.dtype}, "
              f"resolution={profile['transform'][0]}m/px, "
              f"min={np.nanmin(arr):.2f}, max={np.nanmax(arr):.2f}")
    return bands, profiles


# ---------------------------------------------------------------------------
# SCALING
# ---------------------------------------------------------------------------
def scale_sr_band(arr):
    """USGS Collection 2 Level-2 surface reflectance scaling."""
    return arr * 0.0000275 - 0.2


def scale_st_band(arr):
    """USGS Collection 2 Level-2 surface temperature scaling (Kelvin)."""
    return arr * 0.00341802 + 149.0


# ---------------------------------------------------------------------------
# RGB COMPOSITE
# ---------------------------------------------------------------------------
def make_rgb_composite(bands_scaled, clip_percentile=(2, 98)):
    rgb = np.dstack([bands_scaled["red"], bands_scaled["green"], bands_scaled["blue"]])
    rgb = np.clip(rgb, 0, 1)
    stretched = np.zeros_like(rgb)
    for i in range(3):
        ch = rgb[:, :, i]
        lo, hi = np.nanpercentile(ch, clip_percentile)
        stretched[:, :, i] = np.clip((ch - lo) / (hi - lo + 1e-6), 0, 1)
    return stretched


# ---------------------------------------------------------------------------
# NDVI / NDWI
# ---------------------------------------------------------------------------
def compute_ndvi(nir, red):
    return (nir - red) / (nir + red + 1e-6)


def compute_ndwi(green, nir):
    return (green - nir) / (green + nir + 1e-6)


# ---------------------------------------------------------------------------
# RESOLUTION CHECK
# ---------------------------------------------------------------------------
def report_resolution_mismatch(profiles):
    print("\n--- Resolution check ---")
    for name, profile in profiles.items():
        res = profile["transform"][0]
        shape = (profile["height"], profile["width"])
        print(f"  {name:10s}: {res}m/px, grid shape {shape}")
    if "thermal" in profiles and "red" in profiles:
        t_res = profiles["thermal"]["transform"][0]
        r_res = profiles["red"]["transform"][0]
        print(f"\n  NOTE: Thermal product delivered resampled to {t_res}m to match optical {r_res}m grid.")
        print("  Native TIRS resolution is 100m -- this confirms the real resolution gap your SR module targets.")


# ---------------------------------------------------------------------------
# PLOTTING
# ---------------------------------------------------------------------------
def save_plot(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


def plot_rgb_and_thermal(rgb, thermal_celsius, out_prefix="01_rgb_vs_thermal"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(rgb)
    axes[0].set_title("RGB Composite (B4,B3,B2)")
    axes[0].axis("off")
    im = axes[1].imshow(thermal_celsius, cmap="inferno")
    axes[1].set_title("Surface Temperature (°C)")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="°C")
    fig.suptitle("Same scene: visible light vs. thermal emission", fontsize=13)
    save_plot(fig, f"{out_prefix}.png")


def plot_histograms(bands_scaled, thermal_celsius, out_prefix="02_histograms"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, color in zip(["red", "green", "blue", "nir"], ["r", "g", "b", "purple"]):
        data = bands_scaled[name].flatten()
        data = data[~np.isnan(data)]
        axes[0].hist(data, bins=80, alpha=0.5, label=name, color=color)
    axes[0].set_title("Optical band reflectance distributions")
    axes[0].set_xlabel("Reflectance (0-1)")
    axes[0].legend()
    t = thermal_celsius.flatten()
    t = t[~np.isnan(t)]
    axes[1].hist(t, bins=80, color="darkred")
    axes[1].set_title("Surface temperature distribution")
    axes[1].set_xlabel("°C")
    save_plot(fig, f"{out_prefix}.png")


def plot_ndvi_ndwi(ndvi, ndwi, out_prefix="03_ndvi_ndwi"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im0 = axes[0].imshow(ndvi, cmap="RdYlGn", vmin=-1, vmax=1)
    axes[0].set_title("NDVI (vegetation index)")
    axes[0].axis("off")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    im1 = axes[1].imshow(ndwi, cmap="RdBu", vmin=-1, vmax=1)
    axes[1].set_title("NDWI (water index)")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    save_plot(fig, f"{out_prefix}.png")


def plot_semantic_overlay_on_thermal(thermal_celsius, ndvi, ndwi,
                                      ndvi_thresh=0.3, ndwi_thresh=0.0,
                                      out_prefix="04_semantic_overlay"):
    water_mask = ndwi > ndwi_thresh
    veg_mask = ndvi > ndvi_thresh
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(thermal_celsius, cmap="gray")
    ax.contour(water_mask, colors="cyan", linewidths=1.0, levels=[0.5])
    ax.contour(veg_mask, colors="lime", linewidths=0.8, levels=[0.5])
    ax.set_title("Thermal image with NDWI water boundary (cyan)\nand NDVI vegetation boundary (green)")
    ax.axis("off")
    save_plot(fig, f"{out_prefix}.png")

    print("\n--- Semantic mask vs. thermal: quick check ---")
    print(f"  Mean temp over water pixels:      {np.nanmean(thermal_celsius[water_mask]):.2f} °C")
    print(f"  Mean temp over vegetation pixels: {np.nanmean(thermal_celsius[veg_mask]):.2f} °C")
    print(f"  Mean temp over everything else:   {np.nanmean(thermal_celsius[~water_mask & ~veg_mask]):.2f} °C")


# ---------------------------------------------------------------------------
# DIAGNOSTIC CHECK — pinpoints exactly where any NDVI scaling bug lives
# ---------------------------------------------------------------------------
def run_diagnostics(bands_raw, bands_scaled, ndvi, ndwi):
    print("\n" + "=" * 70)
    print("DIAGNOSTICS — tracing NDVI computation end-to-end")
    print("=" * 70)

    idx = slice(500000, 500005)  # arbitrary fixed sample window, same every run

    raw_nir = bands_raw["nir"].flatten()[idx]
    raw_red = bands_raw["red"].flatten()[idx]
    print(f"  Raw NIR sample:  {raw_nir}")
    print(f"  Raw Red sample:  {raw_red}")

    scaled_nir = bands_scaled["nir"].flatten()[idx]
    scaled_red = bands_scaled["red"].flatten()[idx]
    print(f"\n  Scaled NIR sample: {scaled_nir}")
    print(f"  Scaled Red sample: {scaled_red}")

    if not (np.all(scaled_nir >= -0.5) and np.all(scaled_nir <= 1.5)):
        print("\n  [BUG FOUND] Scaled NIR values are NOT in expected reflectance range (~-0.2 to ~1.6).")
        print("  -> scale_sr_band() is not being applied correctly to bands_scaled['nir'].")
        return

    manual_ndvi = (scaled_nir - scaled_red) / (scaled_nir + scaled_red + 1e-6)
    print(f"\n  Manually computed NDVI on these scaled values: {manual_ndvi}")

    pipeline_ndvi = ndvi.flatten()[idx]
    print(f"  Pipeline's actual ndvi variable at same location: {pipeline_ndvi}")

    if np.allclose(manual_ndvi, pipeline_ndvi, atol=1e-3):
        print("\n  [OK] Manual NDVI matches pipeline NDVI. Scaling and formula are BOTH correct.")
        if np.nanmin(ndvi) < -1.5 or np.nanmax(ndvi) > 1.5:
            print("  [NOTE] Overall ndvi array still has extreme outliers elsewhere (likely nodata/edge pixels).")
            print("  This is normal at scene edges. Consider clipping ndvi to [-1, 1] for display:")
            print("      ndvi_clipped = np.clip(ndvi, -1, 1)")
    else:
        print("\n  [BUG FOUND] Manual NDVI does NOT match the pipeline's ndvi variable at this location.")
        print("  -> This means compute_ndvi() is being called with the WRONG inputs somewhere,")
        print("     or there are two different versions of bands_scaled / ndvi in memory.")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("LOADING BANDS")
    print("=" * 70)
    # downsample_factor=2 keeps RAM low; bump to 1 for full resolution once stable
    bands_raw, profiles = load_all_bands(DATA_DIR, BAND_FILES, downsample_factor=2)

    required = {"blue", "green", "red", "nir", "thermal"}
    if not required.issubset(bands_raw.keys()):
        missing = required - bands_raw.keys()
        print(f"\n[STOP] Missing bands: {missing}")
        return

    report_resolution_mismatch(profiles)

    print("\n" + "=" * 70)
    print("SCALING BANDS TO PHYSICAL UNITS")
    print("=" * 70)
    bands_scaled = {
        "blue": scale_sr_band(bands_raw["blue"]),
        "green": scale_sr_band(bands_raw["green"]),
        "red": scale_sr_band(bands_raw["red"]),
        "nir": scale_sr_band(bands_raw["nir"]),
    }
    thermal_kelvin = scale_st_band(bands_raw["thermal"])
    thermal_celsius = thermal_kelvin - 273.15
    print(f"  Thermal range: {np.nanmin(thermal_celsius):.1f}°C to {np.nanmax(thermal_celsius):.1f}°C")

    print("\n" + "=" * 70)
    print("BUILDING RGB COMPOSITE")
    print("=" * 70)
    rgb = make_rgb_composite(bands_scaled)

    print("\n" + "=" * 70)
    print("COMPUTING NDVI / NDWI")
    print("=" * 70)
    ndvi = compute_ndvi(bands_scaled["nir"], bands_scaled["red"])
    ndwi = compute_ndwi(bands_scaled["green"], bands_scaled["nir"])

    # Mask out nodata/edge artifacts: valid NDVI/NDWI are mathematically bounded to [-1, 1].
    # Anything outside that range comes from near-zero denominators at scene-edge nodata
    # pixels, not real signal -- exclude them rather than clip, so the hypothesis-test
    # stats below aren't skewed by a handful of garbage pixels.
    valid_mask = (ndvi >= -1) & (ndvi <= 1) & (ndwi >= -1) & (ndwi <= 1)
    n_total = ndvi.size
    n_valid = np.sum(valid_mask)
    print(f"  Valid pixels: {n_valid}/{n_total} ({100*n_valid/n_total:.2f}%) -- rest are nodata/edge artifacts")

    ndvi[~valid_mask] = np.nan
    ndwi[~valid_mask] = np.nan
    print(f"  NDVI range (valid pixels only): {np.nanmin(ndvi):.2f} to {np.nanmax(ndvi):.2f}")
    print(f"  NDWI range (valid pixels only): {np.nanmin(ndwi):.2f} to {np.nanmax(ndwi):.2f}")

    # Run diagnostics BEFORE plotting, so we catch the bug even if plotting fails
    run_diagnostics(bands_raw, bands_scaled, ndvi, ndwi)

    print("\n" + "=" * 70)
    print("SAVING PLOTS to", OUTPUT_DIR)
    print("=" * 70)
    plot_rgb_and_thermal(rgb, thermal_celsius)
    plot_histograms(bands_scaled, thermal_celsius)
    plot_ndvi_ndwi(ndvi, ndwi)
    plot_semantic_overlay_on_thermal(thermal_celsius, ndvi, ndwi)

    print("\nDone. Plots saved in", OUTPUT_DIR)


if __name__ == "__main__":
    main()