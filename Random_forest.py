import glob
import numpy as np, rasterio, shapefile, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rasterio.features import rasterize
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, accuracy_score, cohen_kappa_score)

# Class names (visual interpretation: please verify)
CLASSES = {
    "Wetland/Crop vegetation": [1, 4],
    "Cloud": [2, 3],
    "Dense vegetation": [5, 6, 7, 8, 9],
    "River water": list(range(10, 20)) + [26],
    "Aquaculture/Waterlogged": [20, 21, 22, 23, 24, 25, 27, 28, 29],
    "Pond/Clear water": list(range(30, 40)),
}
names = list(CLASSES)
poly_class = {p: c for c, n in enumerate(names) for p in CLASSES[n]}

# 1. Read bands 2-7 and polygons
stack = []
for b in range(2, 8):
    with rasterio.open(glob.glob(f"*_SR_B{b}.TIF")[0]) as src:
        stack.append(src.read(1))
        profile = src.profile
stack = np.stack(stack)
valid = np.all(stack > 0, axis=0)
with open("Classified.shp", "rb") as f:
    shapes = [s.__geo_interface__ for s in shapefile.Reader(shp=f).shapes()]
ids = rasterize([(g, i + 1) for i, g in enumerate(shapes)], out_shape=valid.shape,
                transform=profile["transform"], dtype="uint16")

# 2. Training samples (max 1000 pixels per polygon)
rng = np.random.default_rng(42)
X, y, groups = [], [], []
for p, c in poly_class.items():
    rows, cols = np.where((ids == p) & valid)
    k = rng.choice(len(rows), min(len(rows), 1000), replace=False)
    X.append(stack[:, rows[k], cols[k]].T)
    y += [c] * len(k)
    groups += [p] * len(k)
X, y, groups = np.vstack(X), np.array(y), np.array(groups)

# 3. Accuracy test: whole polygons are held out
model = RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                               class_weight="balanced", random_state=42, n_jobs=-1)
pred = np.zeros_like(y)
for tr, te in StratifiedGroupKFold(2, shuffle=True, random_state=42).split(X, y, groups):
    pred[te] = model.fit(X[tr], y[tr]).predict(X[te])

# 4. Confusion matrix and report
idx = range(len(names))
cm = confusion_matrix(y, pred, labels=idx)
report = (f"Overall accuracy: {accuracy_score(y, pred):.3f}\n"
          f"Kappa: {cohen_kappa_score(y, pred):.3f}\n\n"
          + classification_report(y, pred, labels=idx, target_names=names, zero_division=0))
print(report, cm, sep="\n", flush=True)
open("accuracy_report.txt", "w").write(report)
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues",
                                                      xticks_rotation=45, colorbar=False)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=200)

# 5. Classify the whole image
model.fit(X, y)
out = np.zeros(valid.shape, dtype="uint8")
for r in range(0, out.shape[0], 500):
    m = valid[r:r + 500]
    if m.any():
        out[r:r + 500][m] = model.predict(stack[:, r:r + 500][:, m].T) + 1
profile.update(count=1, dtype="uint8", nodata=0, compress="lzw")
with rasterio.open("classified_map.tif", "w", **profile) as dst:
    dst.write(out, 1)
print({i + 1: n for i, n in enumerate(names)})