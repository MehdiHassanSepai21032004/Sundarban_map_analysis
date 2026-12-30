**Satellite Imagery Land Cover Classification (Random Forest)
**
A Python workflow for supervised Land Use / Land Cover (LULC) classification of Landsat Surface Reflectance (SR) imagery using a Random Forest classifier. The script performs polygon-grouped cross-validation to prevent spatial data leakage, outputs accuracy metrics and a confusion matrix, and generates a classified GeoTIFF map.

Table of Contents

Overview

Land Cover Classes

Prerequisites

Input Data Structure

Usage

Outputs

Model Configuration

Project Structure

License

Overview

Random_forest.py automates the following remote sensing classification pipeline:

Band Stacking & Masking: Reads Landsat Surface Reflectance Bands 2–7 (*_SR_B2.TIF through *_SR_B7.TIF) into a multi-band stack and creates a validity mask where all bands have pixel values > 0.

Polygon Rasterization: Reads vector training polygons from Classified.shp and rasterizes them onto the exact grid and spatial transform of the satellite imagery.

Balanced Pixel Sampling: Randomly samples up to 1,000 valid pixels per polygon (using a fixed seed 42 for reproducibility) to build the feature matrix (X), class labels (y), and polygon group IDs (groups).

Spatial Cross-Validation: Evaluates a RandomForestClassifier using 2-fold StratifiedGroupKFold grouped by polygon ID. Holding out entire polygons during validation reduces spatial autocorrelation bias.

Accuracy Assessment: Computes overall accuracy, Cohen's Kappa, and a per-class classification report, and plots a confusion matrix heatmap.

Full-Scene Classification: Retrains the Random Forest model on all sampled training data and predicts classes across the entire image in 500-row chunks to keep memory usage manageable.

Land Cover Classes

Class ID (Output Raster)

Class Name

Shapefile Polygon IDs

0

NoData

—

1

Wetland/Crop vegetation

1, 4

2

Cloud

2, 3

3

Dense vegetation

5–9

4

River water

10–19, 26

5

Aquaculture/Waterlogged

20–25, 27–29

6

Pond/Clear water

30–39

Note: Class names are currently based on visual interpretation and should be verified against ground-truth data before final reporting.

Prerequisites

Ensure you have Python 3.8+ installed, then install the required dependencies:

pip install numpy rasterio pyshp matplotlib scikit-learn


Input Data Structure

Place the following files in the same directory as Random_forest.py:

Landsat Surface Reflectance Bands: Six single-band GeoTIFF files matching the pattern *_SR_B2.TIF through *_SR_B7.TIF (Blue, Green, Red, NIR, SWIR 1, SWIR 2).

Training Shapefile: Classified.shp (along with its companion .shx, .dbf, and .prj files). Ensure the shapefile shares the same Coordinate Reference System (CRS) as the satellite imagery.

Usage

Run the script from your terminal:

python Random_forest.py


The script will print the classification report, confusion matrix, and output class ID mapping to the console, and save the output files to the working directory.

Outputs

Running Random_forest.py produces three files:

accuracy_report.txt — Text summary containing overall accuracy, Cohen's Kappa coefficient, and per-class precision, recall, and F1-score.

confusion_matrix.png — High-resolution (200 DPI) confusion matrix heatmap.

classified_map.tif — Single-band uint8 GeoTIFF (nodata=0, LZW-compressed) containing the predicted land cover class IDs (1–6).

Model Configuration

Classifier: RandomForestClassifier

n_estimators=100

min_samples_leaf=2

class_weight="balanced"

random_state=42

n_jobs=-1 (uses all available CPU cores)

Cross-Validation: StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
