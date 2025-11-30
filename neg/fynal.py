import rasterio
import numpy as np
from sklearn.cluster import KMeans
from scipy import ndimage

# -----------------------------
# Parameters
# -----------------------------
z_thresh = 2.0          # relaxed threshold
min_area = 10
max_area = 20000

# -----------------------------
# Load data
# -----------------------------
thermal_path = "thermal_band.tif"
cloud_path = "cloud_mask.tif"

with rasterio.open(thermal_path) as src:
    thermal = src.read(1).astype(float)
    profile = src.profile

with rasterio.open(cloud_path) as src:
    cloud_mask = src.read(1).astype(bool)

# -----------------------------
# Water mask via k-means
# -----------------------------
flat = thermal.reshape(-1, 1)
kmeans = KMeans(n_clusters=2, random_state=0).fit(flat)
labels = kmeans.labels_.reshape(thermal.shape)

# assume water = lower mean
water_class = np.argmin(kmeans.cluster_centers_)
water_mask = labels == water_class

# Save water mask
with rasterio.open("water_mask.tif", "w", **profile) as dst:
    dst.write(water_mask.astype(np.uint8), 1)

# -----------------------------
# Compute z-score (ignore water/cloud)
# -----------------------------
valid = (~water_mask) & (~cloud_mask)
mean_val = np.mean(thermal[valid])
std_val = np.std(thermal[valid])

z_img = np.zeros_like(thermal, dtype=float)
z_img[valid] = (thermal[valid] - mean_val) / std_val

# Save z-score map
with rasterio.open("z_score_map.tif", "w", **profile) as dst:
    dst.write(z_img.astype(np.float32), 1)

# -----------------------------
# Threshold anomalies
# -----------------------------
anomaly = (np.abs(z_img) > z_thresh) & valid

# Connected component filtering
labeled, num = ndimage.label(anomaly)
sizes = ndimage.sum(anomaly, labeled, range(1, num+1))

keep = [i+1 for i, s in enumerate(sizes) if min_area <= s <= max_area]
anomaly_filtered = np.isin(labeled, keep)

# -----------------------------
# Save anomaly map
# -----------------------------
with rasterio.open("anomaly_map.tif", "w", **profile) as dst:
    dst.write(anomaly_filtered.astype(np.uint8), 1)

print("✅ Done! Files saved:")
print("- water_mask.tif")
print("- z_score_map.tif")
print("- anomaly_map.tif")
