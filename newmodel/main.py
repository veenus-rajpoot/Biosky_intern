import rasterio
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import pipeline
from PIL import Image

# --- New imports for the Neural Network ---
import torch.nn.functional as F
# ------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if device.type == 'cuda':
    print("GPU is available!")
    print("GPU name:", torch.cuda.get_device_name(torch.cuda.current_device()))
else:
    print("GPU not available, running on CPU")


# -------------------------------
# 1. Load thermal .tif image
# -------------------------------
img_path = "/Users/bhoomi/Documents/Biosky/Thermal Anomaly Datasets/LC09_L2SP_141045_20250604_20250605_02_T1_ST_B10.TIF"   # your input tif
with rasterio.open(img_path) as src:
    thermal_img = src.read(1)  # assume single band
    src_profile = src.profile # Save profile for writing later

print("Thermal shape:", thermal_img.shape)  # (H, W)

thermal_norm = (255 * (thermal_img - thermal_img.min()) / (thermal_img.max() - thermal_img.min())).astype(np.uint8)

# -------------------------------
# 2. Convert to patches
# -------------------------------
PATCH_SIZE = 40
STRIDE = 20

def extract_patches(img, patch_size=PATCH_SIZE, stride=STRIDE):
    H, W = img.shape
    patches, coords = [], []
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            patch = img[i:i+patch_size, j:j+patch_size]
            patches.append(patch)
            coords.append((i, j))
    return np.array(patches), coords

patches, coords = extract_patches(thermal_norm)
print("Total patches:", len(patches))

# -------------------------------
# 3. Pretrained DINOv3 for features
# -------------------------------
print("Loading DINOv3 feature extractor pipeline...")
device_index = 0 if device.type == 'cuda' else -1 
feature_extractor = pipeline(
    model="facebook/dinov3-vitb16-pretrain-lvd1689m",
    task="image-feature-extraction",
    device=device_index
)
print("DINOv3 model loaded.")

print("Converting patches to PIL images...")
pil_patches = [Image.fromarray(patch) for patch in patches]

print("Extracting features with DINOv3...")
features_output = feature_extractor(pil_patches, batch_size=64)

features_list = []
for feat_tensor in features_output:
    features_list.append(np.array(feat_tensor).flatten())

features = np.array(features_list)
# Save the input feature dimension
INPUT_DIM = features.shape[1] 
print("Feature shape:", features.shape) # (num_patches, 768)


# -------------------------------
# 4. Train Autoencoder (unsupervised anomaly detection)
# --- THIS SECTION IS NEW ---
# -------------------------------

# --- 4a. Define the Autoencoder Model ---
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128)  # Bottleneck layer
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
            # No final activation, as we want to reconstruct
            # the scaled (positive and negative) input values
        )



    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# --- 4b. Scale features and prepare PyTorch DataLoader ---
print("Scaling features for NN...")
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Convert to PyTorch tensors
features_tensor = torch.tensor(features_scaled, dtype=torch.float32).to(device)

# Create DataLoader
batch_size = 64
train_dataset = TensorDataset(features_tensor, features_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# --- 4c. Training Loop ---
print("Training Autoencoder...")
model = Autoencoder(input_dim=INPUT_DIM).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

num_epochs = 50
for epoch in range(num_epochs):
    epoch_loss = 0
    for data in train_loader:
        inputs, _ = data # We only need the input, target is the same
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, inputs)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
    
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(train_loader):.6f}')

print("Autoencoder training complete.")


# -------------------------------
# 5. Predict anomaly score
# --- THIS SECTION IS MODIFIED ---
# -------------------------------
print("Calculating reconstruction error (anomaly scores)...")
model.eval()  # Set model to evaluation mode
with torch.no_grad():
    # Pass all features through the model at once
    reconstructed_features = model(features_tensor)
    
    # Calculate the MSE loss for *each patch* individually
    # This (N,) tensor is our new anomaly score
    scores_tensor = torch.mean((features_tensor - reconstructed_features)**2, dim=1)
    
    scores = scores_tensor.cpu().numpy()

# `scores` is now a 1D NumPy array where high values mean high anomaly
print("Anomaly scores calculated.")


# -------------------------------
# 6. Map back to image
# -------------------------------
print("Generating anomaly map...")
# We use np.nan to see which pixels were not covered
anomaly_map = np.full_like(thermal_img, np.nan, dtype=np.float32)

# Use np.maximum for overlapping patches to get the highest anomaly score
for (i, j), score in zip(coords, scores):
    # Get the current score in the patch region
    current_score = anomaly_map[i:i+PATCH_SIZE, j:j+PATCH_SIZE]
    # Use np.fmax to handle NaNs correctly
    new_score = np.fmax(current_score, score)
    anomaly_map[i:i+PATCH_SIZE, j:j+PATCH_SIZE] = new_score

# Fill in non-covered areas with 0 (or a low score)
anomaly_map = np.nan_to_num(anomaly_map, nan=0.0)

print("Anomaly map ready:", anomaly_map.shape)

# Save anomaly map
output_filename = "anomaly_map_autoencoder.tif"
# Update profile to float32
src_profile.update(dtype=rasterio.float32, count=1)

with rasterio.open(output_filename, "w", **src_profile) as dst:
    dst.write(anomaly_map, 1)

print(f"Successfully saved anomaly map to {output_filename}")