import matplotlib.pyplot as plt
import numpy as np

# --- CONFIGURATION ---
# These values match your NEW Table I exactly
methods = ['Acoustic Analysis', 'Visual Analysis', 'Proposed System']

# Data (Precision, Recall, Accuracy)
precision = [82.0, 75.0, 87.5]
recall    = [78.5, 70.2, 83.0]
accuracy  = [80.0, 72.0, 85.0]

# Setup the bar chart
x = np.arange(len(methods))
width = 0.25  # Width of the bars

fig, ax = plt.subplots(figsize=(10, 6))

# Plotting the 3 bars for each method
rects1 = ax.bar(x - width, precision, width, label='Precision', color='#80CBC4', edgecolor='grey') # Teal
rects2 = ax.bar(x, recall, width, label='Recall', color='#F5F5F5', edgecolor='black', hatch='//')  # White/Hatch
rects3 = ax.bar(x + width, accuracy, width, label='Accuracy', color='#EF5350', edgecolor='grey')   # Red

# Add Text Labels, Title, and Custom x-axis tick labels
ax.set_ylabel('Performance (%)', fontsize=12, fontweight='bold')
ax.set_title('Fig 6: Performance Comparison (5-Fold Cross-Validation)', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=11, fontweight='bold')
ax.set_ylim(0, 110) # Give space for text above bars
ax.legend(loc='lower right')
ax.grid(axis='y', linestyle='--', alpha=0.5)

# Function to add labels on top of bars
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

plt.tight_layout()

# Save the plot
filename = "Fig6_Accuracy_Comparison.png"
plt.savefig(filename, dpi=300)
print(f"✅ Graph generated successfully: {filename}")
plt.show()