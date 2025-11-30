import cv2
import os
import numpy as np
import matplotlib.pyplot as plt

def create_image_patches(image_path, output_dir, patch_height, patch_width, stride):
    """
    Reads a .tif image, extracts patches, and saves them.
    """
    
    # 1. Read the thermal image
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    
    if image is None:
        print(f"Error: Could not read image from {image_path}")
        return []

    print(f"Original image shape: {image.shape}, Data type: {image.dtype}")

    # 2. Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    img_height, img_width = image.shape[:2]
    saved_patch_paths = []

    # 3. Loop through the image and extract patches
    for y in range(0, img_height - patch_height + 1, stride):
        for x in range(0, img_width - patch_width + 1, stride):
            
            patch = image[y:y + patch_height, x:x + patch_width]
            
            patch_filename = f"patch_y{y}_x{x}.tif"
            output_path = os.path.join(output_dir, patch_filename)
            
            # 4. Save the patch
            cv2.imwrite(output_path, patch)
            saved_patch_paths.append(output_path)
            
    print(f"Successfully created and saved {len(saved_patch_paths)} patches in '{output_dir}'")
    return saved_patch_paths

def display_first_patches(patch_paths, num_to_display=5):
    """
    Displays the first N patches using Matplotlib.
    """
    if not patch_paths:
        print("No patches were found to display.")
        return

    num_to_display = min(len(patch_paths), num_to_display)
    
    fig, axes = plt.subplots(1, num_to_display, figsize=(15, 5))
    
    if num_to_display == 1:
        axes = [axes]
        
    print(f"Displaying the first {num_to_display} patches...")

    for i in range(num_to_display):
        patch_path = patch_paths[i]
        
        patch_img = cv2.imread(patch_path, cv2.IMREAD_UNCHANGED)
        
        ax = axes[i]
        
        # Display the image. 
        if len(patch_img.shape) == 2:
            # --- THIS IS THE CHANGE ---
            # We changed cmap='inferno' to cmap='gray'
            ax.imshow(patch_img, cmap='gray') 
        else:
            ax.imshow(cv2.cvtColor(patch_img, cv2.COLOR_BGR2RGB))
            
        ax.set_title(os.path.basename(patch_path))
        ax.axis('off') 
        
    plt.tight_layout()
    plt.show()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    
    # --- 1. SET YOUR PARAMETERS HERE ---
    
    # I have updated this to use your uploaded file name
    INPUT_IMAGE_PATH = "/Users/bhoomi/Documents/Biosky/Ground_truth_thermal.tif" 
    
    OUTPUT_PATCH_DIR = "groundtruth_thermal_patches_grayscale"
    
    PATCH_HEIGHT = 256  # Your Landsat image is large, so 128 or 256 is a good size
    PATCH_WIDTH = 256
    STRIDE = 256        # Set to patch size for no overlap
    
    # --- 2. RUN THE SCRIPT ---
    
    saved_patches = create_image_patches(
        image_path=INPUT_IMAGE_PATH,
        output_dir=OUTPUT_PATCH_DIR,
        patch_height=PATCH_HEIGHT,
        patch_width=PATCH_WIDTH,
        stride=STRIDE
    )
    
    # Display the first 5 patches
    display_first_patches(saved_patches, num_to_display=5)