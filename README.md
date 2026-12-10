# Predicting Urban Volumetric Density with Global Satellite Data

Respository Format:
```
├───data
│   ├───boundaries
│   ├───buildings
│   ├───geotiff
│   └───grids
├───notebooks
│   ├───build_rf_notebook.py
│   └───random_forest_volume_density.ipynb
├───output
├───scripts
│   ├───geotiff_managing
│   │   ├───check_alignment.py
│   │   ├───geotiff_merge.py
│   │   └───geotiff_writer.py
│   ├───satellite
│   │   ├───__pycache__
│   │   │   └───satellite_features.cpython-314.pyc
│   │   ├───fetch_satellite_data.py
│   │   └───satellite_features.py
│   └───dataset_generate.py
├───venv
├───.gitignore
└───README.md
```

## Running the Model
### 1. Download the model from Hugging Face
Download the `.joblib` file from the [Hugging Face repository](https://huggingface.co/Whack-o/urban-volume-density).
### 2. Create an Area of Interest
Create an Area of Interest (AOI) and save it as a vector geographic data file. There are many online tools to do this. It is recommended to save your file as a GeoPackage (`.gpkg`) file.
### 3. Download Satellite Features as a GeoTIFF File
Modify the `fetch_satellite.data.py` file in the `scripts/satellite` folder to download satellite features per pixel in your AOI. The data will be saved as a single GeoTIFF (`.tif`) file with a seperate band for each feature.
### 4. Run the model
Modify the `run_model.py` file in the `scripts/model` folder to use your AOI vector geographic data file, satellite features GeoTIFF, and `.joblib` file.