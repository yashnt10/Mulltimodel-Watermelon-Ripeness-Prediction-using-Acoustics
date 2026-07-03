import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- ⚠️ UPDATED FILENAMES TO MATCH YOUR SCREENSHOT ---
img_paths = [
    "img_ripe_22.jpg.jpeg",   # Double extension as seen in your folder
    "img_green_05.jpg.jpeg"   # Double extension as seen in your folder
]

def process_and_save(img_path, label, save_name):
    # Check if file exists before trying to open
    if not os.path.exists(img_path):
        print(f"❌ Error: Still can't find '{img_path}'.")
        print("   -> Make sure this script is in the 'MINI_P_PROJECT' folder.")
        return

    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ Error: OpenCV cannot read '{img_path}'. It might be corrupted.")
        return

    # Convert to RGB for Matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Process (Same logic as your main system)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Yellow Mask Range
    lower_yellow = np.array([15, 40, 40])
    upper_yellow = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Calculate Ratio
    yellow_pixels = cv2.countNonZero(mask)
    total_pixels = img.shape[0] * img.shape[1]
    ratio = (yellow_pixels / total_pixels) * 100
    
    # Create the plot (Side by Side)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    
    # Left: Original
    ax[0].imshow(img_rgb)
    ax[0].set_title(f"Original: {label}", fontsize=12, fontweight='bold')
    ax[0].axis('off')
    
    # Right: Mask
    ax[1].imshow(mask, cmap='gray')
    ax[1].set_title(f"Mask (Ratio: {ratio:.2f}%)", fontsize=12, fontweight='bold')
    ax[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    print(f"✅ Generated: {save_name}")
    plt.close()

def main():
    print("🚀 Generating Visual Analysis figures...")
    
    # Generate Fig 4a (Ripe)
    process_and_save(img_paths[0], "Ripe Sample", "Fig4a_Visual_Ripe.png")
    
    # Generate Fig 4b (Unripe)
    process_and_save(img_paths[1], "Unripe Sample", "Fig4b_Visual_Unripe.png")

if __name__ == "__main__":
    main()