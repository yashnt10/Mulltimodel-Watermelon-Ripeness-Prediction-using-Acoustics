import matplotlib.pyplot as plt
import numpy as np

def main():
    # --- DATA FROM YOUR TABLE ---
    methods = ['Acoustic Only', 'Visual Only', 'MINI P (Proposed)']
    
    # metrics
    precision = [82, 75, 94]
    recall    = [78, 70, 91]
    accuracy  = [80, 72, 92]

    x = np.arange(len(methods))  # the label locations
    width = 0.25  # the width of the bars

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plotting the 3 bars for each method
    rects1 = ax.bar(x - width, precision, width, label='Precision', color='#a8dadc') # Light Blue
    rects2 = ax.bar(x, recall, width, label='Recall', color='#f1faee', edgecolor='black') # White/Grey
    rects3 = ax.bar(x + width, accuracy, width, label='Accuracy', color='#e63946') # Red (Highlighting the main metric)

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Fig 6: Performance Comparison of Detection Methods')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11, fontweight='bold')
    ax.legend(loc='lower right')
    
    # Add grid behind bars
    ax.set_ylim(0, 110) # Make room for text on top
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Function to put the numbers on top of the bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()
    
    OUTPUT_FILE = "Fig6_Accuracy_Comparison.png"
    plt.savefig(OUTPUT_FILE)
    print(f"🎉 Graph Generated: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()