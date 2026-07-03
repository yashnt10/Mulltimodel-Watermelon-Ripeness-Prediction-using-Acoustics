import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
# We look inside 'image_dataset/images' because that's usually how those zip files are structured.
# If your images are just sitting in 'image_dataset', change this to "image_dataset"
IMAGE_FOLDER = "image_dataset/images" 
OUTPUT_IMAGE = "Fig2_Visual_Analysis.png"

def main():
    print("--- STARTING VISUAL ANALYSIS ---")
    
    # 1. FIND IMAGES
    if not os.path.exists(IMAGE_FOLDER):
        # Fallback: Maybe the images are directly in the folder?
        IMAGE_FOLDER_ALT = "image_dataset"
        if os.path.exists(IMAGE_FOLDER_ALT):
            print(f"Checking {IMAGE_FOLDER_ALT}...")
            folder_to_use = IMAGE_FOLDER_ALT
        else:
            print("❌ Error: Could not find 'image_dataset' folder.")
            return
    else:
        folder_to_use = IMAGE_FOLDER

    files = [f for f in os.listdir(folder_to_use) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"✅ Found {len(files)} images.")

    if len(files) == 0:
        print("❌ Error: No images found! Check your folder structure.")
        return

    # 2. PICK ONE IMAGE TO PROCESS
    # We will pick the first one just to generate the graph for the paper
    test_image_path = os.path.join(folder_to_use, files[0])
    print(f"Processing image: {files[0]}")

    img = cv2.imread(test_image_path)
    if img is None:
        print("Error reading image.")
        return

    # Convert BGR (OpenCV standard) to RGB (Normal standard)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to HSV (Color space for detecting Yellow)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 3. DEFINE 'YELLOW' & MASK IT
    # Yellow is roughly 20-40 in Hue
    lower_yellow = np.array([15, 40, 40])
    upper_yellow = np.array([45, 255, 255])
    
    # Create the mask (White = Yellow spot, Black = Background)
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # 4. GENERATE THE IEEE PAPER GRAPH
    plt.figure(figsize=(10, 5))

    # Subplot 1: Original Image
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title("Original Input Image")
    plt.axis('off')

    # Subplot 2: The Computer Vision Mask
    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap='gray')
    plt.title("Detected Ground Spot (Yellow)")
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE)
    print(f"🎉 SUCCESS! Graph saved as: {OUTPUT_IMAGE}")

if __name__ == "__main__":
    main()
