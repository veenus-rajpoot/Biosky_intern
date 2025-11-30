import rasterio
import numpy as np
from sklearn.cluster import KMeans
from scipy.ndimage import uniform_filter, generic_filter, label
import matplotlib.pyplot as plt

# -------------------------------
# 1. Load thermal .tif image
# -------------------------------
img_path = "/Users/bhoomi/Documents/Biosky/LC08_L2SP_138045_20250215_20250226_02_T1_ST_B10.TIF"   # <-- change to your file
with rasterio.open(img_path) as src:
    thermal_img = src.read(1).astype(float)

print("Thermal shape:", thermal_img.shape)

# -------------------------------
# 2. Create water/land mask (k-means on temp + local std)
# -------------------------------
# local std to help separate smooth water vs noisy land
local_std = generic_filter(thermal_img, np.std, size=7)

X = np.stack([thermal_img.reshape(-1), local_std.reshape(-1)], axis=1)
kmeans = KMeans(n_clusters=2, random_state=0).fit(X)
labels_img = kmeans.labels_.reshape(thermal_img.shape)

# assign cluster with lower mean as water
means = [thermal_img[labels_img == c].mean() for c in (0, 1)]
water_cluster = int(np.argmin(means))
water_mask = (labels_img == water_cluster).astype(np.uint8)
land_mask = 1 - water_mask

print("Water pixels:", water_mask.sum(), "Land pixels:", land_mask.sum())

# -------------------------------
# 3. Local z-score anomaly detection (only on land)
# -------------------------------
window = 31  # local neighborhood size (odd number)
mean_local = uniform_filter(thermal_img, size=window)
sq_mean_local = uniform_filter(thermal_img ** 2, size=window)
var_local = sq_mean_local - mean_local ** 2
std_local = np.sqrt(np.maximum(var_local, 1e-6))

z_img = (thermal_img - mean_local) / (std_local + 1e-6)

# high |z| = anomaly
z_thresh = 1
binary_anom = (np.abs(z_img) > z_thresh) & (land_mask == 1)

print("Raw anomalies detected:", binary_anom.sum())

# -------------------------------
# 4. Post-process anomalies
# -------------------------------
labeled, n = label(binary_anom)
sizes = np.bincount(labeled.ravel())
keep_labels = [i for i, s in enumerate(sizes) if 50 <= s <= 5000]  # tune min/max area

filtered = np.isin(labeled, keep_labels)

print("Filtered anomalies:", filtered.sum())

# -------------------------------
# 5. Save outputs
# -------------------------------
out_path = "thermal_anomaly_map1.tif"
with rasterio.open(
    out_path, "w",
    driver="GTiff",
    height=filtered.shape[0],
    width=filtered.shape[1],
    count=1,
    dtype=rasterio.uint8
) as dst:
    dst.write(filtered.astype(np.uint8), 1)

print("Saved anomaly map:", out_path)

# -------------------------------
# 6. (Optional) Quick visualization
# -------------------------------
plt.figure(figsize=(15,5))
plt.subplot(1,3,1); plt.title("Thermal Image"); plt.imshow(thermal_img, cmap='hot'); plt.colorbar()
plt.subplot(1,3,2); plt.title("Water Mask"); plt.imshow(water_mask, cmap='Blues')
plt.subplot(1,3,3); plt.title("Anomaly Map"); plt.imshow(filtered, cmap='Reds')
plt.show()
