import joblib
import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import os

from scipy.ndimage import uniform_filter

# Trained Random Forest model
model_path = "./data/models/rf_volume_density.joblib"

# Input GeoTIFF with features
input_path = "./data/inputs/nyc_2025.tif"

# Output path
output_path = "./output/predictions"

tif_filename = "nyc_predictions.tif" # name of .tif file
map_filename = "nyc_map.png" # png file output

# ------------------------------------------

FEATURES = [
    "satellite_B2",
    "satellite_B3",
    "satellite_B4",
    "satellite_B8",
    "satellite_B11",
    "satellite_B12",
    "satellite_NDVI",
    "satellite_NDBI",
    "satellite_VV",
    "satellite_VH",
    "satellite_FABDEM",
    "satellite_B2_mean100m",
    "satellite_B2_mean300m",
    "satellite_B4_mean100m",
    "satellite_B4_mean300m",
    "satellite_B8_mean100m",
    "satellite_B8_std100m",
    "satellite_B8_mean300m",
    "satellite_B8_std300m",
    "satellite_B11_mean100m",
    "satellite_B11_mean300m",
    "satellite_B12_mean100m",
    "satellite_B12_mean300m",
    "satellite_NDVI_mean100m",
    "satellite_NDVI_mean300m",
    "satellite_NDBI_mean100m",
    "satellite_NDBI_std100m",
    "satellite_NDBI_mean300m",
    "satellite_NDBI_std300m",
    "satellite_VV_mean100m",
    "satellite_VV_std100m",
    "satellite_VV_mean300m",
    "satellite_VV_std300m",
    "satellite_VH_mean100m",
    "satellite_VH_mean300m"
]

CONTEXT_BANDS = [
    "satellite_B2",
    "satellite_B4",
    "satellite_B8",
    "satellite_B11",
    "satellite_B12",
    "satellite_NDVI",
    "satellite_NDBI",
    "satellite_VV",
    "satellite_VH"
]

CONTEXT_WINDOWS = {
    "100m": 5,
    "300m": 15
}

TEXTURE_BANDS = {
    "satellite_B8",
    "satellite_NDBI",
    "satellite_VV"
}

rf = joblib.load(model_path)


with rasterio.open(input_path) as src:
    raster = src.read(masked=True).astype(np.float32).filled(np.nan)
    profile = src.profile.copy()
    descriptions = src.descriptions
    crs = src.crs
    transform = src.transform

height, width = raster.shape[1], raster.shape[2]

# Validate spatial resolution and CRS
if crs is None or not crs.is_projected:
    raise ValueError("Input GeoTIFF must use a projected CRS.")

pixel_width = abs(transform.a)
pixel_height = abs(transform.e)

if not (np.isclose(pixel_width, 20, atol=0.1) and
        np.isclose(pixel_height, 20, atol=0.1)):
    raise ValueError(
        f"Expected 20 m pixels. Found {pixel_width} m x {pixel_height} m. "
        "Reproject and resample the input before inference."
    )

# Define expected original raster bands
expected_bands = [
    "B2", "B3", "B4", "B8", "B11", "B12",
    "NDVI", "NDBI", "VV", "VH",
    "COPERNICUS_DEM", "FABDEM"
]

# Use GeoTIFF band descriptions when available.
# Otherwise, assume the expected band order.
if all(name is not None for name in descriptions):
    actual_bands = [
        name.replace("satellite_", "")
        for name in descriptions
    ]
else:
    actual_bands = expected_bands

if raster.shape[0] != len(expected_bands):
    raise ValueError(
        f"Expected {len(expected_bands)} bands, "
        f"but found {raster.shape[0]}."
    )

if set(actual_bands) != set(expected_bands):
    raise ValueError(
        f"Input bands do not match the model's required bands.\n"
        f"Missing: {set(expected_bands) - set(actual_bands)}\n"
        f"Unexpected: {set(actual_bands) - set(expected_bands)}"
    )

# Reorder raster bands to the expected order
band_indices = [actual_bands.index(name) for name in expected_bands]
raster = raster[band_indices]

band_names = ["satellite_" + name for name in expected_bands]

# Create input dataframe
miami = pd.DataFrame(
    raster.reshape(raster.shape[0], -1).T,
    columns=band_names
)

# Create coordinates specific to this input raster
miami_rows, miami_cols = np.indices((height, width))
miami_R = miami_rows.ravel()
miami_C = miami_cols.ravel()

# Local focal statistics function.
# Does not use the LA training grid or global coordinates.
def inference_focal_stats(values, size, want_std=False):
    ok = np.isfinite(values)

    grid = np.zeros((height, width), dtype=np.float32)
    weight = np.zeros((height, width), dtype=np.float32)

    grid[miami_R[ok], miami_C[ok]] = values[ok]
    weight[miami_R[ok], miami_C[ok]] = 1.0

    w = uniform_filter(weight, size, mode="constant")

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_grid = uniform_filter(grid, size, mode="constant") / w
        mean_grid[w < 1e-6] = np.nan

        out_mean = mean_grid.ravel()

        out_std = None

        if want_std:
            squared_grid = grid * grid
            sq = uniform_filter(
                squared_grid, size, mode="constant"
            ) / w

            sq[w < 1e-6] = np.nan

            out_std = np.sqrt(
                np.maximum(sq - mean_grid * mean_grid, 0)
            ).ravel()

    return out_mean, out_std

# Recreate neighborhood features
for band in CONTEXT_BANDS:
    if band not in miami.columns:
        continue

    vals = miami[band].to_numpy(np.float32)

    for label, size in CONTEXT_WINDOWS.items():
        mean, std = inference_focal_stats(
            vals,
            size,
            want_std=band in TEXTURE_BANDS
        )

        miami[f"{band}_mean{label}"] = mean

        if std is not None:
            miami[f"{band}_std{label}"] = std

# Verify that every model feature was generated
missing_features = [
    feature for feature in FEATURES
    if feature not in miami.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

# Select exact model features in training order
miami_X = miami[FEATURES]

# Predict
valid = miami_X.notna().all(axis=1).to_numpy()

miami["predicted_volume_density"] = np.nan

miami.loc[valid, "predicted_volume_density"] = rf.predict(
    miami_X.loc[valid].to_numpy()
)

# Reconstruct prediction grid
pred_grid = miami["predicted_volume_density"].to_numpy(
    np.float32
).reshape(height, width)

# Save prediction GeoTIFF
profile.update(
    count=1,
    dtype="float32",
    nodata=-9999.0,
    compress="lzw"
)

with rasterio.open(os.path.join(output_path, tif_filename), "w", **profile) as dst:
    dst.write(
        np.where(
            np.isfinite(pred_grid),
            pred_grid,
            -9999
        ).astype(np.float32),
        1
    )

# Coarsen from 20 m to 100 m for visualization
def coarsen(g, f=5):
    h = (g.shape[0] // f) * f
    w = (g.shape[1] // f) * f

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        return np.nanmean(
            g[:h, :w].reshape(
                h // f, f, w // f, f
            ),
            axis=(1, 3)
        )

p = coarsen(pred_grid)

# Generate prediction map
vmax = np.nanpercentile(p, 99.5)

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(
    p,
    cmap="magma",
    vmin=0,
    vmax=vmax,
    interpolation="nearest"
)

ax.set_title("Predicted Building Volume Density (m)")
ax.set_axis_off()

fig.colorbar(im, ax=ax, shrink=0.7)

plt.tight_layout()

plt.savefig(
    os.path.join(output_path, map_filename),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Input raster shape:", raster.shape)
print("Input dataframe shape:", miami.shape)
print("Prediction grid shape:", pred_grid.shape)
print("Valid predictions:", valid.sum())
print("Invalid predictions:", (~valid).sum())
print("Output saved in:", output_path)
