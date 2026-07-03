import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_box(ax, x, y, width, height, text, color='#E1F5FE'):
    # Draw rectangle
    rect = patches.Rectangle((x, y), width, height, linewidth=1.5, edgecolor='black', facecolor=color)
    ax.add_patch(rect)
    # Add text
    ax.text(x + width/2, y + height/2, text, ha='center', va='center', fontsize=9, fontweight='bold', wrap=True)

def draw_arrow(ax, x_start, y_start, x_end, y_end):
    ax.annotate("", xy=(x_end, y_end), xytext=(x_start, y_start),
                arrowprops=dict(arrowstyle="->", lw=1.5))

def main():
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # --- SETTINGS ---
    w, h = 2.5, 0.8  # Box width and height
    
    # --- LAYER 1: INPUT ---
    draw_box(ax, 1, 9, w, h, "Microphone Input", '#FFEBEE') # Audio Color
    draw_box(ax, 6.5, 9, w, h, "Camera Input", '#E8F5E9')   # Visual Color

    # --- LAYER 2: PREPROCESSING ---
    draw_box(ax, 1, 7.5, w, h, "Noise Reduction\n(Librosa)", '#FFEBEE')
    draw_box(ax, 6.5, 7.5, w, h, "RGB to HSV\nConversion", '#E8F5E9')
    
    draw_arrow(ax, 2.25, 9, 2.25, 8.3) # Arrow Audio 1->2
    draw_arrow(ax, 7.75, 9, 7.75, 8.3) # Arrow Visual 1->2

    # --- LAYER 3: FEATURE EXTRACTION ---
    draw_box(ax, 1, 6, w, h, "Feature Extraction\n(Spectral Centroid)", '#FFCDD2')
    draw_box(ax, 6.5, 6, w, h, "ROI Segmentation\n(Yellow Mask)", '#C8E6C9')

    draw_arrow(ax, 2.25, 7.5, 2.25, 6.8) # Arrow Audio 2->3
    draw_arrow(ax, 7.75, 7.5, 7.75, 6.8) # Arrow Visual 2->3

    # --- LAYER 4: CLASSIFICATION ---
    draw_box(ax, 1, 4.5, w, h, "K-Means Clustering\n(Unsupervised)", '#EF9A9A')
    draw_box(ax, 6.5, 4.5, w, h, "Ratio Thresholding\n(> 5%)", '#A5D6A7')

    draw_arrow(ax, 2.25, 6, 2.25, 5.3) # Arrow Audio 3->4
    draw_arrow(ax, 7.75, 6, 7.75, 5.3) # Arrow Visual 3->4

    # --- LAYER 5: FUSION ---
    # Big central box
    draw_box(ax, 3.5, 2.5, 3, 1, "Multimodal Fusion Logic\n(Decision Tree)", '#FFF59D')

    # Arrows converging to fusion
    ax.annotate("", xy=(5, 3.5), xytext=(2.25, 4.5), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(5, 3.5), xytext=(7.75, 4.5), arrowprops=dict(arrowstyle="->", lw=1.5))

    # --- LAYER 6: OUTPUT ---
    draw_box(ax, 3.5, 0.5, 3, 1, "Final Prediction\n(RIPE / UNRIPE)", '#B3E5FC')
    draw_arrow(ax, 5, 2.5, 5, 1.5)

    # --- LABELS ---
    ax.text(0.5, 9.4, "DATA ACQUISITION", fontsize=10, color='gray', rotation=90)
    ax.text(0.5, 6.8, "PROCESSING", fontsize=10, color='gray', rotation=90)
    ax.text(0.5, 2.0, "DECISION", fontsize=10, color='gray', rotation=90)

    plt.title("Fig. 2. Revised System Architecture Diagram", fontsize=14)
    plt.savefig("Fig2_Architecture_Diagram.png", bbox_inches='tight')
    print("✅ Diagram Generated: Fig2_Architecture_Diagram.png")
    plt.show()

if __name__ == "__main__":
    main()