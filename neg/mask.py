import numpy as np
from sklearn.cluster import KMeans
# thermal_img: 2D array
H,W = thermal_img.shape
# add local std to help cluster
from scipy.ndimage import generic_filter
local_std = generic_filter(thermal_img.astype(float), np.std, size=7)
X = np.stack([thermal_img.reshape(-1), local_std.reshape(-1)], axis=1)
kmeans = KMeans(n_clusters=2, random_state=0).fit(X)
labels_img = kmeans.labels_.reshape(H,W)

# decide which cluster is water (lower mean)
means = [thermal_img[labels_img==c].mean() for c in (0,1)]
water_cluster = int(np.argmin(means))
water_mask = (labels_img == water_cluster).astype(np.uint8)
