"""
Builds notebooks/random_forest_volume_density.ipynb.

Edit the cell sources here and re-run:
    python notebooks/build_rf_notebook.py
"""

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).with_name("random_forest_volume_density.ipynb")
REPO = "Whack-o/Urban-Vertical-Development-Modeling"

cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ---------------------------------------------------------------------------
md(f"""
# Random forest: building volume density from Sentinel-1/2

<a href="https://colab.research.google.com/github/{REPO}/blob/main/notebooks/random_forest_volume_density.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

Trains a random forest that predicts **building volume density** for every 20 m pixel in the
LA training grid (`LA_region.csv`, produced by `scripts/dataset_generate.py`). It then reports
how well the model recovers **mean** built volume across the urban area.

**Why volume density is the target.** `volume_density = Σ(height × footprint area in pixel) / pixel area`,
so it is in metres: the average building height spread over the whole pixel. It captures horizontal
*and* vertical build. A pixel with one small 30 m building has an `area_weighted_mean_height` of 30 m,
but its volume density might be only 3 m. A pixel covered wall to wall by 30 m buildings is 30 m
on both measures.

**Choices made in this notebook**
* `satellite_COPERNICUS_DEM` is dropped. It is a surface model, so it includes rooftops.
  `satellite_FABDEM` (bare-earth terrain) is kept.
* `num_buildings`, `mean_height` and `area_weighted_mean_height` come from the building footprints, not
  from the satellite data, so they are never used as features.
* A single 20 m pixel of Sentinel data says little about height. Neighbourhood features (100 m and 300 m
  focal mean and std of the bands) add the surrounding urban fabric.
* Neighbouring pixels are strongly correlated, so a random row split would overstate accuracy.
  Train and test are split by **2 km spatial blocks** instead.
* "Urban" means a pixel whose surrounding 500 m window has buildings in ≥ 25 % of its pixels. The model
  trains on all urban pixels plus a small sample of non-urban ones, so it still learns to predict ≈ 0
  in mountains and desert.

Runtime: on a standard Colab CPU runtime, expect roughly 20 to 40 minutes end to end. Use
**Runtime → Change runtime type → High-RAM** if you have it.
""")

# ---------------------------------------------------------------------------
md("## 1. Setup")
code("""
import sys, subprocess, importlib.util

IN_COLAB = "google.colab" in sys.modules

# rasterio is only needed for the GeoTIFF export at the end
if importlib.util.find_spec("rasterio") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio"], check=True)

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
""")

code("""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option("display.float_format", "{:,.3f}".format)
""")

# ---------------------------------------------------------------------------
md("""
## 2. Configuration

`LA_region.csv` is in the shared Drive folder **Building Volume Estimation Project**. The loader below
looks for it in the usual places. If it is not found, open the folder in Google Drive, choose
**Organize → Add shortcut → My Drive**, and re-run. You can also set `DATA_PATH` yourself.
""")
code("""
DATA_PATH = None                      # e.g. "/content/drive/MyDrive/Building Volume Estimation Project/LA_region.csv"
DATA_FILE_NAME = "LA_region.csv"
SHARED_FOLDER_ID = "1F75M7ySCCiSeywN_vJE7WAfFB13w0tSL"   # "Building Volume Estimation Project"

OUTPUT_DIR = Path("/content/drive/MyDrive/building_volume_rf_outputs" if IN_COLAB else "output/rf")
CACHE_PATH = Path("/content/LA_region.parquet" if IN_COLAB else "output/rf/LA_region.parquet")

PIXEL_SIZE = 20          # metres; must match dataset_generate.py
CRS = "EPSG:32611"       # UTM 11N; must match dataset_generate.py

TARGET = "volume_density"
DROP_COLUMNS = ["satellite_COPERNICUS_DEM"]           # surface model (includes buildings)
LABEL_COLUMNS = ["num_buildings", "mean_height", "area_weighted_mean_height", "volume_density"]
COORD_COLUMNS = ["x_min", "y_min", "x_max", "y_max"]

# Neighbourhood (focal) features: window size in pixels -> name suffix
CONTEXT_BANDS = ["satellite_B2", "satellite_B4", "satellite_B8", "satellite_B11", "satellite_B12",
                 "satellite_NDVI", "satellite_NDBI", "satellite_VV", "satellite_VH"]
CONTEXT_WINDOWS = {"100m": 5, "300m": 15}
TEXTURE_BANDS = ["satellite_B8", "satellite_NDBI", "satellite_VV"]   # also get focal std

# Urban region definition
URBAN_WINDOW = 25                    # pixels (500 m)
URBAN_MIN_BUILT_FRACTION = 0.25      # share of pixels in the window containing buildings

# Sampling / validation
BLOCK_SIZE_M = 2_000                 # spatial CV block
AGG_CELL_M = 1_000                   # cell size for "mean" evaluation
TEST_FRACTION = 0.2
NONURBAN_SAMPLE_FRACTION = 0.05
MAX_TRAIN_ROWS = 2_000_000
SEED = 42

RF_PARAMS = dict(
    n_estimators=150,
    min_samples_leaf=20,
    max_features=0.33,
    max_samples=400_000,   # rows bootstrapped per tree; keeps fit time + model size manageable
    n_jobs=-1,
    random_state=SEED,
)

PREDICT_FULL_MAP = True    # predict every pixel and export a GeoTIFF
SAVE_MODEL = True

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
""")

# ---------------------------------------------------------------------------
md("## 3. Load data")
code("""
def find_data_path():
    if DATA_PATH:
        return Path(DATA_PATH)
    drive_root = Path("/content/drive")
    candidates = [
        drive_root / "MyDrive" / DATA_FILE_NAME,
        drive_root / "MyDrive" / "Building Volume Estimation Project" / DATA_FILE_NAME,
        drive_root / ".shortcut-targets-by-id" / SHARED_FOLDER_ID / "Building Volume Estimation Project" / DATA_FILE_NAME,
        Path("/content") / DATA_FILE_NAME,
        Path("output") / DATA_FILE_NAME,
    ]
    for p in candidates:
        if p.exists():
            return p
    for pattern in [f".shortcut-targets-by-id/*/*/{DATA_FILE_NAME}", f"MyDrive/*/{DATA_FILE_NAME}"]:
        hits = sorted(drive_root.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"Could not find {DATA_FILE_NAME}. Add a shortcut to the 'Building Volume Estimation Project' "
        "folder in My Drive (Organize -> Add shortcut), or set DATA_PATH."
    )


if CACHE_PATH.exists():
    df = pd.read_parquet(CACHE_PATH)
    print(f"Loaded cache {CACHE_PATH}")
else:
    src = find_data_path()
    print(f"Reading {src} ({src.stat().st_size / 1e9:.2f} GB) ...")
    header = pd.read_csv(src, nrows=0).columns.tolist()
    usecols = [c for c in header if c not in DROP_COLUMNS]
    dtypes = {c: "float32" for c in usecols}
    dtypes.update({c: "float64" for c in COORD_COLUMNS})   # UTM northings need float64
    t0 = time.time()
    try:
        df = pd.read_csv(src, usecols=usecols, dtype=dtypes, engine="pyarrow")
    except Exception as e:
        print(f"pyarrow engine failed ({e}); falling back to the C engine")
        df = pd.read_csv(src, usecols=usecols, dtype=dtypes)
    print(f"Read in {time.time() - t0:.0f}s")
    df.to_parquet(CACHE_PATH)

df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
print(f"{len(df):,} pixels, {df.shape[1]} columns, {df.memory_usage(deep=True).sum() / 1e9:.2f} GB in memory")
df.head()
""")

code("""
SATELLITE_COLUMNS = [c for c in df.columns if c.startswith("satellite_")]
print("Satellite bands used:", SATELLITE_COLUMNS)

df[LABEL_COLUMNS + SATELLITE_COLUMNS].describe(percentiles=[0.5, 0.9, 0.99, 0.999]).T
""")

# ---------------------------------------------------------------------------
md("""
## 4. Rebuild the raster grid

Each CSV row is one grid cell, so its row/column index can be recovered from the coordinates.
This lets us compute neighbourhood features with fast image filters.
""")
code("""
X0 = df["x_min"].min()
Y1 = df["y_max"].max()
df["col"] = np.rint((df["x_min"] - X0) / PIXEL_SIZE).astype(np.int32)
df["row"] = np.rint((Y1 - df["y_max"]) / PIXEL_SIZE).astype(np.int32)
N_ROWS, N_COLS = int(df["row"].max()) + 1, int(df["col"].max()) + 1

dupes = df.duplicated(["row", "col"]).sum()
assert dupes == 0, f"{dupes} duplicate grid cells - was the CSV appended to twice?"
print(f"Grid {N_ROWS:,} x {N_COLS:,} = {N_ROWS * N_COLS / 1e6:.1f} M cells; "
      f"{len(df) / (N_ROWS * N_COLS):.0%} covered by the dataset")

R = df["row"].to_numpy()
C = df["col"].to_numpy()


def focal_stats(values, size, want_std=False):
    \"\"\"NaN-aware focal mean (and optionally std) over a size x size window, sampled back at each pixel.\"\"\"
    ok = np.isfinite(values)
    grid = np.zeros((N_ROWS, N_COLS), np.float32)
    weight = np.zeros((N_ROWS, N_COLS), np.float32)
    grid[R[ok], C[ok]] = values[ok]
    weight[R[ok], C[ok]] = 1.0

    w = uniform_filter(weight, size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = uniform_filter(grid, size, mode="constant") / w
        mean[w < 1e-6] = np.nan
        out_mean = mean[R, C]
        out_std = None
        if want_std:
            grid *= grid
            sq = uniform_filter(grid, size, mode="constant") / w
            sq[w < 1e-6] = np.nan
            out_std = np.sqrt(np.maximum(sq - mean * mean, 0))[R, C]
    return out_mean, out_std
""")

code("""
t0 = time.time()
for band in CONTEXT_BANDS:
    if band not in df.columns:
        continue
    vals = df[band].to_numpy(np.float32)
    for label, size in CONTEXT_WINDOWS.items():
        mean, std = focal_stats(vals, size, want_std=band in TEXTURE_BANDS)
        df[f"{band}_mean{label}"] = mean
        if std is not None:
            df[f"{band}_std{label}"] = std
    print(f"  {band} done ({time.time() - t0:.0f}s)")

# Urban mask (from labels: used only to choose where to train/evaluate, never as a feature)
built = (df["num_buildings"].to_numpy() > 0).astype(np.float32)
df["built_fraction_500m"], _ = focal_stats(built, URBAN_WINDOW)
df["urban"] = df["built_fraction_500m"] >= URBAN_MIN_BUILT_FRACTION
print(f"Urban pixels: {df['urban'].sum():,} ({df['urban'].mean():.1%} of the grid, "
      f"{df['urban'].sum() * PIXEL_SIZE**2 / 1e6:,.0f} km2)")
""")

# ---------------------------------------------------------------------------
md("## 5. Features, spatial train/test split, sampling")
code("""
FEATURES = [c for c in df.columns
            if c.startswith("satellite_") and c not in DROP_COLUMNS]
assert not set(FEATURES) & set(LABEL_COLUMNS)
print(f"{len(FEATURES)} features")

valid = df[FEATURES + [TARGET]].notna().all(axis=1).to_numpy()
print(f"Rows with complete features: {valid.mean():.1%}")

# Spatial blocks -> test/train
bx = np.floor(df["x_min"].to_numpy() / BLOCK_SIZE_M).astype(np.int64)
by = np.floor(df["y_min"].to_numpy() / BLOCK_SIZE_M).astype(np.int64)
block_id = bx * 1_000_000 + by
blocks = np.unique(block_id)
rng = np.random.default_rng(SEED)
test_blocks = blocks[rng.random(len(blocks)) < TEST_FRACTION]
df["is_test"] = np.isin(block_id, test_blocks)

urban = df["urban"].to_numpy()
is_test = df["is_test"].to_numpy()
keep = urban | (rng.random(len(df)) < NONURBAN_SAMPLE_FRACTION)
train_idx = np.flatnonzero(valid & ~is_test & keep)
if len(train_idx) > MAX_TRAIN_ROWS:
    train_idx = rng.choice(train_idx, MAX_TRAIN_ROWS, replace=False)
test_idx = np.flatnonzero(valid & is_test)

print(f"Blocks: {len(blocks):,} ({len(test_blocks):,} test)")
print(f"Train rows: {len(train_idx):,} ({urban[train_idx].mean():.0%} urban)")
print(f"Test rows:  {len(test_idx):,} ({urban[test_idx].mean():.0%} urban)")
""")

# ---------------------------------------------------------------------------
md("## 6. Train the random forest")
code("""
X_train = df[FEATURES].to_numpy(np.float32)[train_idx]
y_train = df[TARGET].to_numpy(np.float32)[train_idx]

params = dict(RF_PARAMS)
if params.get("max_samples") and params["max_samples"] >= len(train_idx):
    params["max_samples"] = None

rf = RandomForestRegressor(**params)
t0 = time.time()
rf.fit(X_train, y_train)
print(f"Trained {rf.n_estimators} trees on {len(train_idx):,} rows in {(time.time() - t0) / 60:.1f} min")
del X_train
""")

# ---------------------------------------------------------------------------
md("## 7. Evaluate on held-out spatial blocks")
code("""
def predict_chunked(model, X, chunk=500_000):
    return np.concatenate([model.predict(X[i:i + chunk]) for i in range(0, len(X), chunk)])


X_test = df[FEATURES].to_numpy(np.float32)[test_idx]
y_test = df[TARGET].to_numpy(np.float32)[test_idx]
p_test = predict_chunked(rf, X_test)

test = df.iloc[test_idx][["x_min", "y_min", "urban", "num_buildings", "area_weighted_mean_height"]].copy()
test["observed"] = y_test
test["predicted"] = p_test


def metrics(obs, pred):
    return {
        "n": len(obs),
        "R2": r2_score(obs, pred),
        "RMSE (m)": mean_squared_error(obs, pred) ** 0.5,
        "MAE (m)": mean_absolute_error(obs, pred),
        "mean observed (m)": obs.mean(),
        "mean predicted (m)": pred.mean(),
        "bias (%)": 100 * (pred.mean() - obs.mean()) / obs.mean() if obs.mean() else np.nan,
    }


# Mean at 1 km cells: the scale the model is meant to be used at
test["cell_x"] = np.floor(test["x_min"] / AGG_CELL_M).astype(np.int64)
test["cell_y"] = np.floor(test["y_min"] / AGG_CELL_M).astype(np.int64)
cells = (test.groupby(["cell_x", "cell_y"])
             .agg(observed=("observed", "mean"), predicted=("predicted", "mean"),
                  urban_share=("urban", "mean"), n=("observed", "size")))
cells = cells[cells["n"] >= 0.8 * (AGG_CELL_M / PIXEL_SIZE) ** 2]   # mostly complete cells only
urban_cells = cells[cells["urban_share"] >= 0.5]

u = test[test["urban"]]
results = pd.DataFrame({
    "Pixel (20 m), urban": metrics(u["observed"].to_numpy(), u["predicted"].to_numpy()),
    "Pixel (20 m), all": metrics(test["observed"].to_numpy(), test["predicted"].to_numpy()),
    f"{AGG_CELL_M // 1000} km mean, urban cells": metrics(urban_cells["observed"].to_numpy(), urban_cells["predicted"].to_numpy()),
    f"{AGG_CELL_M // 1000} km mean, all cells": metrics(cells["observed"].to_numpy(), cells["predicted"].to_numpy()),
}).T
results
""")

md("""
### Mean built volume, urban region

The headline numbers: mean volume density (m³ of building per m² of land) across the urban area,
observed vs predicted. `area_weighted_mean_height` is shown alongside for comparison. It is much higher
because it ignores how much of each pixel is actually built on.
""")
code("""
built_u = u[u["num_buildings"] > 0]
summary = pd.Series({
    "Urban test area (km2)": len(u) * PIXEL_SIZE**2 / 1e6,
    "Mean volume density, observed (m)": u["observed"].mean(),
    "Mean volume density, predicted (m)": u["predicted"].mean(),
    "Total built volume, observed (million m3)": u["observed"].sum() * PIXEL_SIZE**2 / 1e6,
    "Total built volume, predicted (million m3)": u["predicted"].sum() * PIXEL_SIZE**2 / 1e6,
    "Mean area-weighted height of built pixels (m) [reference]": built_u["area_weighted_mean_height"].mean(),
})
summary.to_frame("value")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

lim = np.nanpercentile(u["observed"], 99.5)
hb = axes[0].hexbin(u["observed"], u["predicted"], gridsize=80, bins="log", cmap="viridis",
                    extent=(0, lim, 0, lim), mincnt=1)
axes[0].plot([0, lim], [0, lim], "w--", lw=1)
axes[0].set(xlabel="Observed volume density (m)", ylabel="Predicted (m)",
            title=f"20 m pixels, urban test blocks  (R² {results.iloc[0]['R2']:.2f})")
fig.colorbar(hb, ax=axes[0], label="pixels")

lim = np.nanpercentile(cells["observed"], 99.5) * 1.05
axes[1].scatter(cells["observed"], cells["predicted"], s=6, alpha=0.5, c=cells["urban_share"], cmap="plasma")
axes[1].plot([0, lim], [0, lim], "k--", lw=1)
axes[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="Observed mean volume density (m)", ylabel="Predicted mean (m)",
            title=f"{AGG_CELL_M // 1000} km cell means, test blocks  (R² {results.iloc[3]['R2']:.2f})")
plt.tight_layout()
plt.show()
""")

code("""
# Error by observed density class: random forests shrink the extremes (underpredict towers, overpredict sparse areas)
bins = [0, 0.01, 1, 2, 4, 8, 16, 32, np.inf]
labels = ["0", "0-1", "1-2", "2-4", "4-8", "8-16", "16-32", "32+"]
u_cls = u.assign(cls=pd.cut(u["observed"], bins, labels=labels, right=False),
                 abs_err=(u["predicted"] - u["observed"]).abs())
(u_cls.groupby("cls", observed=True)
      .agg(pixels=("observed", "size"), mean_observed=("observed", "mean"),
           mean_predicted=("predicted", "mean"), MAE=("abs_err", "mean")))
""")

# ---------------------------------------------------------------------------
md("## 8. Feature importance (permutation, on urban test pixels)")
code("""
sample = rng.choice(np.flatnonzero(test["urban"].to_numpy()), min(20_000, int(test["urban"].sum())), replace=False)
t0 = time.time()
perm = permutation_importance(rf, X_test[sample], y_test[sample], n_repeats=3, random_state=SEED, n_jobs=-1)
print(f"{time.time() - t0:.0f}s")

imp = pd.Series(perm.importances_mean, index=FEATURES).sort_values()
imp.tail(20).plot.barh(figsize=(7, 7), title="Permutation importance (drop in R²)")
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------------------
md("## 9. Predict the full region, map it, export GeoTIFF")
code("""
if PREDICT_FULL_MAP:
    X_all = df[FEATURES].to_numpy(np.float32)
    ok = np.isfinite(X_all).all(axis=1)
    pred_all = np.full(len(df), np.nan, np.float32)
    t0 = time.time()
    pred_all[ok] = predict_chunked(rf, X_all[ok])
    df["predicted"] = pred_all
    del X_all
    print(f"Predicted {ok.sum():,} pixels in {(time.time() - t0) / 60:.1f} min")

    urban_all = df["urban"].to_numpy()
    print(f"Whole urban region ({urban_all.sum() * PIXEL_SIZE**2 / 1e6:,.0f} km2, train + test):")
    print(f"  mean volume density observed  {df.loc[urban_all, TARGET].mean():.3f} m")
    print(f"  mean volume density predicted {df.loc[urban_all, 'predicted'].mean():.3f} m")
""")

code("""
def to_grid(values, dtype=np.float32):
    g = np.full((N_ROWS, N_COLS), np.nan, dtype)
    g[R, C] = values
    return g


if PREDICT_FULL_MAP:
    obs_grid = to_grid(df[TARGET].to_numpy(np.float32))
    pred_grid = to_grid(df["predicted"].to_numpy(np.float32))

    # Show at 100 m (5x5 block means) so the figure is readable
    def coarsen(g, f=5):
        h, w = (g.shape[0] // f) * f, (g.shape[1] // f) * f
        return np.nanmean(g[:h, :w].reshape(h // f, f, w // f, f), axis=(1, 3))

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN blocks outside the county
        o, p = coarsen(obs_grid), coarsen(pred_grid)
    vmax = np.nanpercentile(o, 99.5)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), sharex=True, sharey=True)
    for ax, img, title, cmap, vlim in [
        (axes[0], o, "Observed volume density (m)", "magma", (0, vmax)),
        (axes[1], p, "Predicted volume density (m)", "magma", (0, vmax)),
        (axes[2], p - o, "Predicted - observed (m)", "RdBu_r", (-vmax / 2, vmax / 2)),
    ]:
        im = ax.imshow(img, cmap=cmap, vmin=vlim[0], vmax=vlim[1], interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout()
    plt.show()
""")

code("""
if PREDICT_FULL_MAP:
    import rasterio
    from rasterio.transform import from_origin

    tif_path = OUTPUT_DIR / "predicted_volume_density_LA_20m.tif"
    profile = dict(driver="GTiff", height=N_ROWS, width=N_COLS, count=2, dtype="float32", crs=CRS,
                   transform=from_origin(X0, Y1, PIXEL_SIZE, PIXEL_SIZE), nodata=np.nan,
                   compress="deflate", predictor=3, tiled=True)
    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(pred_grid, 1)
        dst.write(obs_grid, 2)
        dst.set_band_description(1, "predicted_volume_density_m")
        dst.set_band_description(2, "observed_volume_density_m")
    print(f"Wrote {tif_path}")
""")

# ---------------------------------------------------------------------------
md("## 10. Save model and metrics")
code("""
import json, joblib

results.to_csv(OUTPUT_DIR / "metrics.csv")
summary.to_frame("value").to_csv(OUTPUT_DIR / "urban_mean_summary.csv")
imp.sort_values(ascending=False).to_csv(OUTPUT_DIR / "permutation_importance.csv", header=["importance"])
with open(OUTPUT_DIR / "features.json", "w") as f:
    json.dump({"features": FEATURES, "target": TARGET, "dropped": DROP_COLUMNS,
               "context_windows": CONTEXT_WINDOWS, "rf_params": params}, f, indent=2)

if SAVE_MODEL:
    t0 = time.time()
    joblib.dump(rf, OUTPUT_DIR / "rf_volume_density.joblib", compress=3)
    print(f"Saved model in {time.time() - t0:.0f}s")
print("Outputs in", OUTPUT_DIR)
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {
    "colab": {"provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
